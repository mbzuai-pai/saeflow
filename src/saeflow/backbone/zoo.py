"""Pick the right backbone adapter for a model, so the user does not have to.

SAEFlow can already tap a causal language model, an encoder, a diffusion
transformer, and anything that is an :class:`torch.nn.Module`. What it could not
do was answer the first question a new user has -- *which of those is my model?*
-- which meant reading a guide before running anything.

:func:`backbone_for` answers it from the model. Given a Hub id it reads the
config, which is a few kilobytes rather than the weights, and dispatches on the
declared architecture; given a module it reads ``model.config`` if there is one
and inspects the layer stack otherwise. What comes back is the same adapter you
would have constructed by hand, so nothing is hidden and every keyword still
reaches it.

Use :func:`describe_model` to see the decision, and the shape of what you would
be tapping, before committing to a download.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch import nn

from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger
from saeflow._internal.typing import DeviceLike, DTypeLike
from saeflow.activation.batch import HookPoint
from saeflow.backbone.base import BackboneAdapter
from saeflow.backbone.dit import find_block_stack
from saeflow.backbone.generic import GenericBackbone
from saeflow.backbone.language import (
    _LAYER_STACK_PATHS,
    BidirectionalLMBackbone,
    CausalLMBackbone,
    TransformerLMBackbone,
)
from saeflow.backbone.pipeline import PipelineBackbone
from saeflow.backbone.stacks import _resolve_stack, block_hook_points, find_stacks
from saeflow.backbone.vision import AudioEncoderBackbone, VisionEncoderBackbone

__all__ = ["FAMILIES", "ModelReport", "backbone_for", "describe_model"]

_log = get_logger(__name__)

#: Attributes a generation pipeline keeps its denoiser under, best first.
_PIPELINE_MODULES: tuple[str, ...] = ("transformer", "unet")

#: Family name to the adapter that handles it.
FAMILIES: dict[str, type[TransformerLMBackbone]] = {
    "causal_lm": CausalLMBackbone,
    "masked_lm": BidirectionalLMBackbone,
    "vision_encoder": VisionEncoderBackbone,
    "audio_encoder": AudioEncoderBackbone,
}

#: Architecture-name suffix to family, longest first so that ``ForCausalLM``
#: settles ``GPTNeoXForCausalLM`` before any shorter suffix can.
_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("ForConditionalGeneration", "causal_lm"),
    ("ForSequenceClassification", "masked_lm"),
    ("ForTokenClassification", "masked_lm"),
    ("ForImageClassification", "vision_encoder"),
    ("ForSemanticSegmentation", "vision_encoder"),
    ("ForAudioClassification", "audio_encoder"),
    ("ForCTC", "audio_encoder"),
    ("ForQuestionAnswering", "masked_lm"),
    ("ForCausalLM", "causal_lm"),
    ("LMHeadModel", "causal_lm"),
    ("ForMaskedLM", "masked_lm"),
)

#: ``model_type`` values, for configs whose architecture list is absent or
#: uninformative (a bare ``BertModel``, say). A family here means the dispatcher
#: knows which adapter fits; the models actually run are in ``TESTED_MODELS``.
_MODEL_TYPES: dict[str, str] = {
    # Text encoders.
    "albert": "masked_lm",
    "bert": "masked_lm",
    "camembert": "masked_lm",
    "deberta": "masked_lm",
    "deberta-v2": "masked_lm",
    "distilbert": "masked_lm",
    "electra": "masked_lm",
    "esm": "masked_lm",
    "modernbert": "masked_lm",
    "mpnet": "masked_lm",
    "roberta": "masked_lm",
    "xlm-roberta": "masked_lm",
    # Encoder-decoders: the encoder stack is the default tap; pass
    # stack="decoder" for the other one.
    "bart": "masked_lm",
    "mbart": "masked_lm",
    "pegasus": "masked_lm",
    "t5": "masked_lm",
    # Decoder-only language models.
    "bloom": "causal_lm",
    "cohere": "causal_lm",
    "dbrx": "causal_lm",
    "exaone": "causal_lm",
    "falcon": "causal_lm",
    "gemma": "causal_lm",
    "gemma2": "causal_lm",
    "gemma3_text": "causal_lm",
    "glm": "causal_lm",
    "gpt2": "causal_lm",
    "gpt_bigcode": "causal_lm",
    "gpt_neo": "causal_lm",
    "gpt_neox": "causal_lm",
    "gptj": "causal_lm",
    "granite": "causal_lm",
    "internlm2": "causal_lm",
    "llama": "causal_lm",
    "mamba": "causal_lm",
    "mamba2": "causal_lm",
    "minicpm": "causal_lm",
    "mistral": "causal_lm",
    "mixtral": "causal_lm",
    "nemotron": "causal_lm",
    "olmo": "causal_lm",
    "olmo2": "causal_lm",
    "opt": "causal_lm",
    "phi": "causal_lm",
    "phi3": "causal_lm",
    "qwen2": "causal_lm",
    "qwen2_moe": "causal_lm",
    "qwen3": "causal_lm",
    "qwen3_moe": "causal_lm",
    "rwkv": "causal_lm",
    "stablelm": "causal_lm",
    "starcoder2": "causal_lm",
    # Vision encoders: patch embeddings, so the input is pixel_values.
    "beit": "vision_encoder",
    "deit": "vision_encoder",
    "dinov2": "vision_encoder",
    "swin": "vision_encoder",
    "vit": "vision_encoder",
    "vit_mae": "vision_encoder",
    # Audio encoders: a convolutional front-end, so the input is input_values.
    "hubert": "audio_encoder",
    "wav2vec2": "audio_encoder",
    "wavlm": "audio_encoder",
}

#: Dual-tower models, where "which stack" is a question only the user can answer.
#: Dispatching either way is wrong half the time, so refuse with the options.
_AMBIGUOUS: dict[str, str] = {
    "clip": "CLIP has a text tower and a vision tower",
    "siglip": "SigLIP has a text tower and a vision tower",
    "align": "ALIGN has a text tower and a vision tower",
    "blip": "BLIP has a text tower and a vision tower",
    "whisper": "Whisper has an audio encoder and a text decoder",
}


@dataclass(frozen=True)
class ModelReport:
    """What :func:`describe_model` worked out about a model.

    Parameters
    ----------
    family
        The chosen family: a key of ``FAMILIES``, or ``"generic"``.
    adapter
        Name of the adapter class that would be constructed.
    stacks
        Every candidate layer stack found, path to layer count. More than one
        means the choice is ambiguous and ``stack=`` is worth passing.
    reason
        How the family was decided, in one phrase.
    """

    family: str
    adapter: str
    stacks: dict[str, int]
    reason: str

    def __repr__(self) -> str:
        stacks = ", ".join(f"{path}[{n}]" for path, n in self.stacks.items()) or "none found"
        return f"ModelReport(family={self.family!r}, adapter={self.adapter}, stacks={stacks})"


def _family_from_config(config: Any) -> tuple[str, str] | None:
    """Classify a Hugging Face config, returning ``(family, reason)``."""
    # Checked before the architecture suffixes, which cannot tell an
    # encoder-decoder from a decoder: T5 and BART both declare
    # ``ForConditionalGeneration``, and dispatching them as causal sends them to
    # AutoModelForCausalLM, which refuses to load either.
    if getattr(config, "is_encoder_decoder", False):
        return "masked_lm", "config.is_encoder_decoder; taps the encoder stack"
    for architecture in getattr(config, "architectures", None) or []:
        for suffix, family in _SUFFIXES:
            if architecture.endswith(suffix):
                return family, f"architecture {architecture!r}"
    model_type = str(getattr(config, "model_type", "")).lower()
    if model_type in _AMBIGUOUS:
        raise ConfigError(
            f"{_AMBIGUOUS[model_type]}, so there is no single right answer to which one to "
            f"tap. Load it yourself and construct the adapter you want -- "
            f"VisionEncoderBackbone(model.vision_model, ...) or "
            f"BidirectionalLMBackbone(model.text_model, ...)."
        )
    if model_type in _MODEL_TYPES:
        return _MODEL_TYPES[model_type], f"model_type {model_type!r}"
    if getattr(config, "is_decoder", False):
        return "causal_lm", "config.is_decoder"
    return None


def _pipeline_class(model_name: str) -> str | None:
    """Return the ``diffusers`` pipeline class a repo declares, if it declares one.

    A pipeline repository has no model config -- it has ``model_index.json``,
    naming the class and its components. Reading that is a few hundred bytes,
    so the check stays as cheap as the config check beside it.
    """
    try:
        import json

        from huggingface_hub import hf_hub_download
    except ImportError:  # pragma: no cover - depends on the environment
        return None
    try:
        path = hf_hub_download(model_name, "model_index.json")
    except Exception:
        return None
    name = json.loads(Path(path).read_text(encoding="utf-8")).get("_class_name")
    return str(name) if name else None


def _is_pipeline(model: Any) -> bool:
    """Whether an object is a generation pipeline rather than a plain module."""
    return (
        not isinstance(model, nn.Module)
        and callable(model)
        and any(hasattr(model, part) for part in _PIPELINE_MODULES)
    )


def _pipeline_module(model: Any) -> str:
    """Name the denoiser inside a pipeline: the transformer, or the U-Net."""
    for part in _PIPELINE_MODULES:
        if isinstance(getattr(model, part, None), nn.Module):
            return part
    raise ConfigError(
        f"{type(model).__name__} looks like a pipeline but exposes none of "
        f"{list(_PIPELINE_MODULES)}. Pass module= to PipelineBackbone yourself."
    )


def _load_config(model_name: str) -> Any:
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ConfigError(
            "loading a model by name requires the 'transformers' extra: "
            "pip install 'saeflow[transformers]'"
        ) from exc
    return transformers.AutoConfig.from_pretrained(model_name)


def describe_model(model: str | nn.Module) -> ModelReport:
    """Report which adapter :func:`backbone_for` would choose, and why.

    Downloads a config but never weights, so it is cheap enough to run before
    deciding whether to pull a 70B checkpoint.

    Parameters
    ----------
    model
        Hub id, local path, or an already-built module.

    Returns
    -------
    ModelReport
        The family, the adapter, and every candidate layer stack.

    Examples
    --------
    >>> from torch import nn
    >>> plain = nn.Sequential(nn.Linear(4, 4))
    >>> describe_model(plain).family
    'generic'
    """
    if isinstance(model, str):
        if (pipeline_class := _pipeline_class(model)) is not None:
            return ModelReport(
                family="pipeline",
                adapter=PipelineBackbone.__name__,
                stacks={},
                reason=f"model_index.json declares {pipeline_class}",
            )
        config: Any = _load_config(model)
        stacks: dict[str, int] = {}
    else:
        if _is_pipeline(model):
            denoiser = getattr(model, (part := _pipeline_module(model)))
            return ModelReport(
                family="pipeline",
                adapter=PipelineBackbone.__name__,
                stacks={f"{part}.{find_block_stack(denoiser)}": _depth(denoiser)},
                reason=f"callable exposing a {part} module",
            )
        config = getattr(model, "config", None)
        stacks = {p: len(v) for p, v in find_stacks(model, _LAYER_STACK_PATHS).items()}
    decided = _family_from_config(config) if config is not None else None
    if decided is None:
        return ModelReport(
            family="generic",
            adapter=GenericBackbone.__name__,
            stacks=stacks,
            reason="no recognised architecture; treating it as a plain module",
        )
    family, reason = decided
    return ModelReport(
        family=family, adapter=FAMILIES[family].__name__, stacks=stacks, reason=reason
    )


def _pipeline_backbone(
    pipeline: Any,
    *,
    layers: Sequence[int] | None,
    hook_points: Sequence[HookPoint | str] | None,
    device: DeviceLike | None,
    dtype: DTypeLike | None,
    reduce: str | None = None,
    site: str = "output",
    hook_prefix: str = "block",
    **kwargs: Any,
) -> BackboneAdapter:
    """Wrap a pipeline, resolving ``layers`` against its denoiser's block stack."""
    module = _pipeline_module(pipeline)
    denoiser = getattr(pipeline, module)
    if hook_points is None:
        if layers is None:
            raise ConfigError(
                f"tapping a {type(pipeline).__name__} needs layers=[...] or hook_points=[...]; "
                f"its {module} has {_depth(denoiser)} blocks"
            )
        hook_points = block_hook_points(
            denoiser,
            layers,
            stack_path=find_block_stack(denoiser),
            prefix=hook_prefix,
            site=site,
            reduce=reduce,
        )
    return PipelineBackbone(
        pipeline, module=module, hook_points=hook_points, device=device, dtype=dtype, **kwargs
    )


def _depth(denoiser: nn.Module) -> int:
    """Count the blocks in a denoiser's transformer stack, or 0 if unreadable."""
    try:
        return len(_resolve_stack(denoiser, find_block_stack(denoiser)))
    except Exception:  # pragma: no cover - reporting must not fail
        return 0


def backbone_for(
    model: str | nn.Module,
    *,
    layers: Sequence[int] | None = None,
    hook_points: Sequence[HookPoint | str] | None = None,
    device: DeviceLike | None = None,
    dtype: DTypeLike | None = None,
    stack: str | None = None,
    **kwargs: Any,
) -> BackboneAdapter:
    """Build the adapter that suits ``model``.

    Parameters
    ----------
    model
        Hub id, local path, or an already-built module.
    layers
        Layer indices to tap. Ignored for a generic module, which needs
        ``hook_points``.
    hook_points
        Explicit taps, as an alternative to ``layers``.
    device
        Device to place the model on.
    dtype
        Dtype to load the model in.
    stack
        Substring selecting among several layer stacks, for example
        ``"decoder"`` on an encoder-decoder model.
    **kwargs
        Forwarded to the adapter.

    Returns
    -------
    BackboneAdapter
        A ready adapter: causal, bidirectional, or generic.

    Raises
    ------
    ConfigError
        If the model is unrecognised and no ``hook_points`` were given, since
        there is then nothing to tap.

    Notes
    -----
    Diffusion transformers are not dispatched to here. They need a timestep
    sampler and a noise schedule, which are modelling choices rather than
    something to infer, so construct :class:`~saeflow.DiTBackbone` directly.
    """
    report = describe_model(model)
    if report.family == "pipeline":
        if isinstance(model, str):
            raise ConfigError(
                f"{model!r} is a generation pipeline ({report.reason}). Load it with "
                "diffusers and pass the pipeline object, so the sampling arguments -- "
                "steps, guidance, resolution -- stay yours to choose."
            )
        return _pipeline_backbone(
            model, layers=layers, hook_points=hook_points, device=device, dtype=dtype, **kwargs
        )
    if report.family == "generic":
        if isinstance(model, str):
            raise ConfigError(
                f"could not classify {model!r} ({report.reason}). Load it yourself and pass "
                "the module with explicit hook_points."
            )
        if not hook_points:
            raise ConfigError(
                f"{type(model).__name__} is not a recognised transformer family "
                f"({report.reason}), so there is no default tap. Pass hook_points=[...]; "
                f"candidate layer stacks are {sorted(report.stacks) or 'none'}."
            )
        return GenericBackbone(model, hook_points, device=device, dtype=dtype, **kwargs)

    adapter = FAMILIES[report.family]
    _log.info(
        "%s -> %s (%s)",
        model if isinstance(model, str) else type(model).__name__,
        report.adapter,
        report.reason,
    )
    if isinstance(model, str):
        return adapter.from_pretrained(
            model,
            layers=layers,
            hook_points=hook_points,
            device=device,
            dtype=dtype,
            stack=stack,
            **kwargs,
        )
    return adapter(
        model,
        layers=layers,
        hook_points=hook_points,
        device=device,
        dtype=dtype,
        stack=stack,
        **kwargs,
    )
