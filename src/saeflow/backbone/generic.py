"""Backbone adapter for arbitrary PyTorch modules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from torch import Tensor, nn

from saeflow._internal.typing import DeviceLike, DTypeLike
from saeflow.activation.batch import HookPoint
from saeflow.backbone.base import BaseBackbone

__all__ = ["GenericBackbone"]


class GenericBackbone(BaseBackbone):
    """Wrap any ``nn.Module`` and tap it at the given module paths.

    Handles the three common batch shapes without configuration: a bare tensor
    is passed positionally, a tuple/list is unpacked positionally, and a
    mapping is passed as keyword arguments (after dropping SAEFlow's own
    provenance keys).

    Parameters
    ----------
    model
        The module to run.
    hook_points
        Taps to capture.
    device
        Device to move the model to.
    dtype
        Dtype to cast the model to.
    freeze
        Put the model in eval mode and disable gradients.
    forward_keys
        When batches are mappings, restrict the forwarded keyword arguments to
        these keys. ``None`` forwards everything except provenance-only keys.

    Examples
    --------
    >>> import torch
    >>> from torch import nn
    >>> mlp = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 4))
    >>> backbone = GenericBackbone(mlp, [HookPoint(name="hidden", module="1")])
    >>> out = backbone(torch.zeros(3, 4))
    >>> tuple(out["hidden"].values.shape)
    (3, 16)
    """

    def __init__(
        self,
        model: nn.Module,
        hook_points: Sequence[HookPoint | str],
        *,
        device: DeviceLike | None = None,
        dtype: DTypeLike | None = None,
        freeze: bool = True,
        forward_keys: Sequence[str] | None = None,
    ) -> None:
        super().__init__(model, hook_points, device=device, dtype=dtype, freeze=freeze)
        self.forward_keys = tuple(forward_keys) if forward_keys is not None else None

    def _move(self, value: Any) -> Any:
        return value.to(self.device) if isinstance(value, Tensor) else value

    def run_model(self, batch: Any) -> Any:
        """Call the wrapped model with the batch unpacked appropriately."""
        if isinstance(batch, Mapping):
            if self.forward_keys is not None:
                kwargs = {k: self._move(batch[k]) for k in self.forward_keys if k in batch}
            else:
                kwargs = {
                    k: self._move(v) for k, v in batch.items() if k not in self.PROVENANCE_ONLY_KEYS
                }
            if set(kwargs) == {"inputs"}:
                return self.model(kwargs["inputs"])
            return self.model(**kwargs)
        if isinstance(batch, tuple | list):
            return self.model(*(self._move(v) for v in batch))
        return self.model(self._move(batch))
