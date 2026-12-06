"""Backbone adapters for transformer language models.

Both adapters accept any Hugging Face-style model: what differs is the
default hook layout and the provenance that makes sense downstream. Causal
models are usually tapped after each decoder block and have a BOS token worth
discarding; bidirectional encoders are tapped after each encoder layer and
have symmetric padding on both sides of the sequence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Self

from torch import Tensor, nn

from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger
from saeflow._internal.typing import DeviceLike, DTypeLike
from saeflow.activation.batch import HookPoint
from saeflow.backbone.base import BaseBackbone
from saeflow.backbone.stacks import find_stack, find_stacks

__all__ = [
    "BidirectionalLMBackbone",
    "CausalLMBackbone",
    "TransformerLMBackbone",
    "find_layer_stack",
    "find_layer_stacks",
]

_log = get_logger(__name__)

#: Attribute paths that hold a per-layer module list, most specific first.
#: Every entry here has been checked against a real model; adding a path is
#: what turns a family from "read the source" into a one-liner.
_LAYER_STACK_PATHS: tuple[str, ...] = (
    "model.layers",  # Llama, Mistral, Qwen, Gemma, Phi, OLMo, Cohere, GLM
    "model.decoder.layers",  # OPT, BART/mBART decoder
    "model.language_model.layers",  # LLaVA and other VLM language towers
    "transformer.h",  # GPT-2, GPT-J, Falcon, EXAONE-3.5
    "transformer.blocks",  # MPT
    "transformer.layer",  # DistilBERT
    "gpt_neox.layers",  # GPT-NeoX, Pythia
    "backbone.layers",  # Mamba
    "rwkv.blocks",  # RWKV
    "encoder.block",  # T5 encoder
    "decoder.block",  # T5 decoder
    "encoder.layer",  # BERT, RoBERTa, DeBERTa
    "esm.encoder.layer",  # ESM-2
    "encoder.encoder.layers",  # fairseq-style protein and RNA encoders
    "text_model.encoder.layers",  # CLIP / SigLIP text tower
    "vision_model.encoder.layers",  # CLIP / SigLIP vision tower
    "model.vision_tower.encoder.layers",  # VLM vision towers
    "encoder.layers",  # generic encoders, BART/mBART encoder
    "decoder.layers",  # generic decoders
    "layers",
    "blocks",
    "h",
)


def find_layer_stacks(model: nn.Module) -> dict[str, nn.ModuleList]:
    """Return every per-layer module list found on ``model``, keyed by path."""
    return find_stacks(model, _LAYER_STACK_PATHS)


def find_layer_stack(model: nn.Module, stack: str | None = None) -> str:
    """Locate the per-layer module list of a transformer.

    Parameters
    ----------
    model
        The model to inspect.
    stack
        Substring selecting among several candidates, for example ``"decoder"``
        on an encoder-decoder model. Required when the choice is ambiguous and
        you care which side you get.

    Returns
    -------
    str
        Dotted path to the ``nn.ModuleList`` holding the transformer layers.

    Raises
    ------
    HookError
        If no stack is found, or if ``stack`` matches none or several.
    """
    return find_stack(model, _LAYER_STACK_PATHS, stack=stack, kind="layer")


class TransformerLMBackbone(BaseBackbone):
    """Shared implementation for transformer language-model adapters.

    Parameters
    ----------
    model
        The transformer to run.
    hook_points
        Explicit taps. Mutually exclusive with ``layers``.
    layers
        Layer indices to tap, using the auto-detected layer stack. Negative
        indices count from the end.
    stack
        Substring choosing among several layer stacks, for example
        ``"decoder"`` on an encoder-decoder model. Without it the first
        candidate wins and a warning names the alternatives.
    hook_prefix
        Name prefix for auto-generated hooks; the hook for layer ``i`` is named
        ``f"{hook_prefix}_{i}"``.
    device, dtype, freeze
        See :class:`~saeflow.backbone.base.BaseBackbone`.
    forward_keys
        Keys forwarded to the model from a mapping batch.
    """

    #: Default name prefix for auto-generated hook points.
    default_hook_prefix = "layer"

    #: Batch keys forwarded to the wrapped model.
    default_forward_keys: tuple[str, ...] = (
        "input_ids",
        "attention_mask",
        "token_type_ids",
        # Only reaches an encoder-decoder tapped on its decoder side; the
        # encoder-only path drops them.
        "decoder_input_ids",
        "decoder_attention_mask",
    )

    def __init__(
        self,
        model: nn.Module,
        *,
        hook_points: Sequence[HookPoint | str] | None = None,
        layers: Sequence[int] | None = None,
        stack: str | None = None,
        hook_prefix: str | None = None,
        device: DeviceLike | None = None,
        dtype: DTypeLike | None = None,
        freeze: bool = True,
        forward_keys: Sequence[str] | None = None,
    ) -> None:
        if (hook_points is None) == (layers is None):
            raise ConfigError("provide exactly one of 'hook_points' or 'layers'")
        if layers is not None:
            stack_path = find_layer_stack(model, stack)
            module: Any = model
            for part in stack_path.split("."):
                module = getattr(module, part)
            depth = len(module)
            prefix = hook_prefix or self.default_hook_prefix
            resolved: list[HookPoint] = []
            for raw in layers:
                index = raw + depth if raw < 0 else raw
                if not 0 <= index < depth:
                    raise ConfigError(
                        f"layer {raw} is out of range for a model with {depth} layers"
                    )
                resolved.append(
                    HookPoint(name=f"{prefix}_{index}", module=f"{stack_path}.{index}", index=0)
                )
            hook_points = resolved
            _log.info("tapping %s at layers %s", stack_path, [h.name for h in resolved])

        super().__init__(model, hook_points or [], device=device, dtype=dtype, freeze=freeze)
        self.forward_keys = tuple(forward_keys or self.default_forward_keys)

    #: The ``transformers`` auto-class that loads this family.
    hf_auto_class: ClassVar[str] = "AutoModel"

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        layers: Sequence[int] | None = None,
        hook_points: Sequence[HookPoint | str] | None = None,
        device: DeviceLike | None = None,
        dtype: DTypeLike | None = None,
        stack: str | None = None,
        **model_kwargs: Any,
    ) -> Self:
        """Load a pretrained Hugging Face model and wrap it.

        Parameters
        ----------
        model_name
            Hub id or local path.
        layers
            Layer indices to tap.
        hook_points
            Explicit taps, as an alternative to ``layers``.
        device
            Device to place the model on.
        dtype
            Dtype to load the model in.
        stack
            Substring selecting among several layer stacks, for example
            ``"decoder"`` on an encoder-decoder model.
        **model_kwargs
            Forwarded to the auto-class named by ``hf_auto_class``.

        Returns
        -------
        TransformerLMBackbone
            The wrapped model, of whichever subclass this was called on.

        Raises
        ------
        ConfigError
            If ``transformers`` is not installed.
        """
        model = _load_hf_model(cls.hf_auto_class, model_name, dtype, **model_kwargs)
        return cls(
            model,
            layers=layers,
            hook_points=hook_points,
            device=device,
            dtype=dtype,
            stack=stack,
        )

    def run_model(self, batch: Any) -> Any:
        """Call the model with the token tensors from ``batch``."""
        if isinstance(batch, Tensor):
            return self.model(input_ids=batch.to(self.device))
        if not isinstance(batch, Mapping):
            raise ConfigError(
                f"{type(self).__name__} expects a tensor of token ids or a mapping, got "
                f"{type(batch).__name__}"
            )
        kwargs = {
            key: batch[key].to(self.device)
            for key in self.forward_keys
            if key in batch and isinstance(batch[key], Tensor)
        }
        if not kwargs:
            raise ConfigError(
                f"batch has none of the expected keys {list(self.forward_keys)}; "
                f"got {sorted(batch)}"
            )
        if (encoder := self._encoder_only()) is not None:
            return encoder(**{k: v for k, v in kwargs.items() if not k.startswith("decoder_")})
        return self.model(**kwargs)

    def _encoder_only(self) -> nn.Module | None:
        """Return the encoder when every tap is inside it, else ``None``.

        An encoder-decoder run through its own ``forward`` insists on decoder
        inputs it has no use for here -- ``T5Model(input_ids=...)`` raises rather
        than returning encoder activations. Calling the encoder directly is both
        the fix and the cheaper path, since the decoder pass is wasted work when
        nothing taps it.

        Gated on ``config.is_encoder_decoder`` and not merely on having an
        ``encoder`` attribute: in the BERT family that attribute is the internal
        layer container, which takes ``hidden_states`` rather than ``input_ids``,
        so calling it directly skips the embeddings and raises.
        """
        if not getattr(getattr(self.model, "config", None), "is_encoder_decoder", False):
            return None
        encoder = getattr(self.model, "encoder", None)
        if isinstance(encoder, nn.Module) and all(
            hook.module.startswith("encoder.") for hook in self.hook_points
        ):
            return encoder
        return None

    def extract_provenance(self, batch: Any) -> dict[str, Any]:
        """Attach token ids, attention mask, and sample ids."""
        if isinstance(batch, Tensor):
            return {"token_ids": batch}
        return super().extract_provenance(batch)


class CausalLMBackbone(TransformerLMBackbone):
    """Adapter for decoder-only (causal) language models.

    Hooks the residual stream after each block, so the hook names are
    ``resid_post_<layer>``. Loads through ``AutoModelForCausalLM``, which keeps
    the language-modelling head attached -- required if you intend to measure
    :class:`~saeflow.evaluation.downstream.LossRecoveredEvaluator`.

    Parameters
    ----------
    model, hook_points, layers, stack, hook_prefix, device, dtype, freeze, forward_keys
        See :class:`TransformerLMBackbone`, which defines them all; this
        subclass only changes the three defaults described above.

    Examples
    --------
    >>> backbone = CausalLMBackbone.from_pretrained(  # doctest: +SKIP
    ...     "EleutherAI/pythia-70m", layers=[3, 5], dtype="bfloat16"
    ... )
    >>> backbone.hook_names  # doctest: +SKIP
    ('resid_post_3', 'resid_post_5')
    """

    default_hook_prefix = "resid_post"
    default_forward_keys = ("input_ids", "attention_mask")
    hf_auto_class = "AutoModelForCausalLM"


class BidirectionalLMBackbone(TransformerLMBackbone):
    """Adapter for encoder-only (bidirectional) language models.

    Covers BERT-family text encoders and protein language models such as
    ESM-2, whose activations are a common SAE target.

    Hooks each encoder layer's output, so the hook names are
    ``encoder_layer_<layer>``. Forwards ``token_type_ids`` in addition to the
    causal pair, since BERT-family models use segment embeddings.

    Parameters
    ----------
    model, hook_points, layers, stack, hook_prefix, device, dtype, freeze, forward_keys
        See :class:`TransformerLMBackbone`, which defines them all; this
        subclass only changes the three defaults described above.

    Examples
    --------
    >>> backbone = BidirectionalLMBackbone.from_pretrained(  # doctest: +SKIP
    ...     "google-bert/bert-base-uncased", layers=[6]
    ... )
    >>> backbone.hook_names  # doctest: +SKIP
    ('encoder_layer_6',)
    """

    default_hook_prefix = "encoder_layer"
    default_forward_keys = (
        "input_ids",
        "attention_mask",
        "token_type_ids",
        "decoder_input_ids",
        "decoder_attention_mask",
    )
    hf_auto_class = "AutoModel"


def _load_hf_model(
    auto_class: str,
    model_name: str,
    dtype: DTypeLike | None,
    **model_kwargs: Any,
) -> nn.Module:
    """Import ``transformers`` lazily and load a pretrained model."""
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ConfigError(
            "loading pretrained language models requires the 'transformers' extra: "
            "pip install 'saeflow[transformers]'"
        ) from exc
    from saeflow._internal.device import resolve_dtype

    if dtype is not None:
        model_kwargs.setdefault("dtype", resolve_dtype(dtype))
    return getattr(transformers, auto_class).from_pretrained(model_name, **model_kwargs)
