"""Backbone adapter for models whose unit of work is a procedure."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from torch import Tensor, nn

from saeflow._internal.device import resolve_device, resolve_dtype
from saeflow._internal.logging_utils import get_logger
from saeflow._internal.typing import DeviceLike, DTypeLike
from saeflow.activation.batch import HookPoint
from saeflow.activation.hooks import resolve_module
from saeflow.backbone.base import BaseBackbone

__all__ = ["PipelineBackbone"]

_log = get_logger(__name__)


class PipelineBackbone(BaseBackbone):
    """Capture activations from a procedure rather than from a single forward.

    Some models are not called once. A diffusion pipeline runs a sampling loop,
    a decoder runs beam search, an agent runs a rollout -- the interesting
    activations come from inside a procedure that invokes one module repeatedly,
    and the object you hold is a coordinator, not an ``nn.Module``.

    This adapter separates the two roles: ``pipeline`` is whatever gets called,
    and ``module`` names the ``nn.Module`` inside it that carries the taps and
    that device, dtype, and freezing apply to. A hook that fires more than once
    needs a ``reduce`` policy on its :class:`~saeflow.activation.batch.HookPoint`;
    without one it raises rather than discarding activations.

    Parameters
    ----------
    pipeline
        The callable to run. Need not be an ``nn.Module``.
    module
        Dotted path from ``pipeline`` to the module to hook, such as
        ``"transformer"``. An empty string hooks the pipeline itself, which
        requires it to be an ``nn.Module``.
    hook_points
        Taps, relative to ``module``.
    call
        ``(pipeline, batch) -> Any``, run inside the capture. ``None`` uses the
        default: a mapping batch becomes keyword arguments, a tensor or sequence
        is passed positionally, and ``call_kwargs`` is merged in.
    call_kwargs
        Static keyword arguments merged into every default call --
        ``num_inference_steps``, ``guidance_scale``, ``output_type``. Ignored
        when ``call`` is given, since that callable decides everything.
    device
        Device to move the pipeline to. ``None`` leaves it where it is.
    dtype
        Dtype to cast the pipeline to. ``None`` leaves it unchanged.
    freeze
        Put the hooked module in eval mode and disable gradients. Also silences
        the pipeline's progress bar if it has one: a bar per training step is
        thousands of lines of noise.

    Examples
    --------
    >>> import torch
    >>> from torch import nn
    >>> class Loop:  # a pipeline is anything callable
    ...     def __init__(self, net): self.net = net
    ...     def __call__(self, *, rounds):
    ...         x = torch.zeros(2, 4)
    ...         for _ in range(rounds): x = self.net(x)
    ...         return x
    >>> loop = Loop(nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 4)))
    >>> backbone = PipelineBackbone(
    ...     loop,
    ...     module="net",
    ...     hook_points=[HookPoint(name="mid", module="0", reduce="concat")],
    ...     call_kwargs={"rounds": 3},
    ... )
    >>> tuple(backbone({})["mid"].values.shape)  # three rounds, stacked
    (6, 8)
    """

    def __init__(
        self,
        pipeline: Any,
        *,
        module: str,
        hook_points: Sequence[HookPoint | str],
        call: Callable[[Any, Any], Any] | None = None,
        call_kwargs: Mapping[str, Any] | None = None,
        device: DeviceLike | None = None,
        dtype: DTypeLike | None = None,
        freeze: bool = True,
    ) -> None:
        target = resolve_module(pipeline, module)
        # Placement prefers the pipeline over the tapped module: moving only the
        # transformer would leave the VAE and text encoder on another device and
        # fail mid-call, with a message about neither. A pipeline that cannot be
        # moved as a whole falls back to the module, which is all there is.
        if device is not None or dtype is not None:
            _place(pipeline if hasattr(pipeline, "to") else target, device, dtype)
        super().__init__(target, hook_points, freeze=freeze)
        self.pipeline = pipeline
        self.call_kwargs = dict(call_kwargs or {})
        self._call = call
        if freeze and (quiet := getattr(pipeline, "set_progress_bar_config", None)):
            quiet(disable=True)

    def run_model(self, batch: Any) -> Any:
        """Run the procedure once, with the hooks already installed."""
        if self._call is not None:
            return self._call(self.pipeline, batch)
        if isinstance(batch, Mapping):
            kwargs = {k: v for k, v in batch.items() if k not in self.PROVENANCE_ONLY_KEYS}
            return self.pipeline(**{**kwargs, **self.call_kwargs})
        if isinstance(batch, Tensor):
            return self.pipeline(batch, **self.call_kwargs)
        return self.pipeline(*batch, **self.call_kwargs)


def _place(pipeline: Any, device: DeviceLike | None, dtype: DTypeLike | None) -> None:
    """Move a pipeline or module, tolerating the several ``to`` signatures in the wild."""
    target = resolve_device(device) if device is not None else None
    torch_dtype = resolve_dtype(dtype) if dtype is not None else None
    if isinstance(pipeline, nn.Module):
        pipeline.to(device=target, dtype=torch_dtype)
        return
    # diffusers pipelines take positional device and keyword dtype, and older
    # ones reject a None device outright.
    if torch_dtype is not None:
        pipeline.to(dtype=torch_dtype)
    if target is not None:
        pipeline.to(target)
