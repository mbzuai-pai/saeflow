"""The backbone contract.

A backbone's only job is to turn input batches into raw activations. It owns no
optimizer, no loss, and no knowledge of what consumes its output -- that
separation is what lets one expensive forward pass feed a dozen sparse
autoencoders.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any, Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from saeflow._internal.device import resolve_device, resolve_dtype
from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger
from saeflow._internal.typing import DeviceLike, DTypeLike
from saeflow.activation.batch import ActivationBatch, HookPoint
from saeflow.activation.hooks import HookManager
from saeflow.activation.intervention import Edit, InterventionManager

__all__ = ["BackboneAdapter", "BaseBackbone"]

_log = get_logger(__name__)


@runtime_checkable
class BackboneAdapter(Protocol):
    """Structural type for anything that can produce activation batches."""

    @property
    def hook_points(self) -> Sequence[HookPoint]:
        """The taps this backbone captures."""
        ...

    @property
    def hook_names(self) -> Sequence[str]:
        """Names of the captured taps."""
        ...

    def forward(self, batch: Any) -> Mapping[str, ActivationBatch]:
        """Run one forward pass and return the captured activations."""
        ...

    def d_model(self, hook_name: str) -> int:
        """Return the activation width at ``hook_name``."""
        ...

    def d_models(self) -> dict[str, int]:
        """Return the activation widths discovered so far, keyed by hook name."""
        ...

    def run_model(self, batch: Any) -> Any:
        """Invoke the wrapped model and return its raw output."""
        ...

    def intervene(self, edits: Mapping[str, Any]) -> AbstractContextManager[None]:
        """Replace activations at the given hooks for the duration of a block."""
        ...


class BaseBackbone(nn.Module, ABC):
    """Base class for backbone adapters.

    Handles device/dtype placement, hook installation, provenance assembly, and
    the no-grad / eval-mode discipline that keeps activation generation cheap
    and side-effect free. Subclasses supply two things: how to call the wrapped
    model (:meth:`run_model`), and what provenance the inputs carry
    (:meth:`extract_provenance`).

    Parameters
    ----------
    model
        The wrapped PyTorch model.
    hook_points
        Taps to capture. Strings are parsed by :meth:`HookPoint.parse`.
    device
        Device to move the model to. ``None`` leaves it where it is.
    dtype
        Dtype to cast the model to. ``None`` leaves it unchanged.
    freeze
        Put the model in eval mode and disable gradients (default ``True``).
        SAE training never updates the backbone.
    """

    #: Mapping keys that describe provenance and must not reach the model.
    PROVENANCE_ONLY_KEYS = frozenset({"sample_ids", "timesteps", "token_ids"})

    def __init__(
        self,
        model: nn.Module,
        hook_points: Sequence[HookPoint | str],
        *,
        device: DeviceLike | None = None,
        dtype: DTypeLike | None = None,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        parsed = [HookPoint.parse(h) for h in hook_points]
        if not parsed:
            raise ConfigError(f"{type(self).__name__} requires at least one hook point")
        self.model = model
        self._hook_points = tuple(parsed)
        self._hook_manager = HookManager(model, self._hook_points, detach=True)
        self._d_model: dict[str, int] = {}
        self._interventions: InterventionManager | None = None
        self._warned: set[str] = set()
        self._warned_provenance: set[tuple[str, tuple[str, ...]]] = set()
        self.frozen = freeze

        if device is not None or dtype is not None:
            self.model.to(
                device=resolve_device(device) if device is not None else None,
                dtype=resolve_dtype(dtype) if dtype is not None else None,
            )
        if freeze:
            self.model.eval()
            self.model.requires_grad_(False)

    # -- introspection -----------------------------------------------------

    @property
    def hook_points(self) -> tuple[HookPoint, ...]:
        """The taps this backbone captures."""
        return self._hook_points

    @property
    def hook_names(self) -> tuple[str, ...]:
        """Names of the captured taps."""
        return tuple(h.name for h in self._hook_points)

    @property
    def device(self) -> torch.device:
        """Device of the wrapped model's first parameter or buffer."""
        for tensor in list(self.model.parameters()) + list(self.model.buffers()):
            return tensor.device
        return torch.device("cpu")

    def d_model(self, hook_name: str) -> int:
        """Return the activation width at ``hook_name``.

        Widths are learned on the first forward pass; call :meth:`probe` to
        determine them ahead of time.

        Parameters
        ----------
        hook_name
            The hook to query.

        Returns
        -------
        int
            The size of the last activation dimension.

        Raises
        ------
        ConfigError
            If no forward pass has captured that hook yet.
        """
        if hook_name not in self._d_model:
            raise ConfigError(
                f"activation width for hook {hook_name!r} is unknown; run probe() or one "
                "forward pass first"
            )
        return self._d_model[hook_name]

    def d_models(self) -> dict[str, int]:
        """Return the known activation widths keyed by hook name."""
        return dict(self._d_model)

    def intervene(self, edits: Mapping[str, Edit]) -> AbstractContextManager[None]:
        """Replace activations at the given hooks for the duration of a block.

        The counterpart to reading activations: hooks used for their return
        value rather than their side effect. This is what lets an evaluator ask
        what the *model* does with a reconstruction, rather than how close the
        reconstruction is in activation space.

        Parameters
        ----------
        edits
            Hook name to a callable mapping the captured activation to its
            replacement.

        Returns
        -------
        contextlib.AbstractContextManager
            A context manager installing the edits for its duration.

        Examples
        --------
        >>> with backbone.intervene({"resid_post_8": sf.zero_ablate}):  # doctest: +SKIP
        ...     ablated = backbone.run_model(batch)
        """
        if self._interventions is None:
            self._interventions = InterventionManager(self.model, self._hook_points)
        return self._interventions.apply(edits)

    def probe(self, batch: Any) -> dict[str, int]:
        """Run one forward pass to discover activation widths.

        Parameters
        ----------
        batch
            A representative input batch. A small one is enough.

        Returns
        -------
        dict of str to int
            Activation width per hook name.
        """
        self.forward(batch)
        return self.d_models()

    # -- subclass contract -------------------------------------------------

    @abstractmethod
    def run_model(self, batch: Any) -> Any:
        """Invoke the wrapped model on ``batch``.

        Parameters
        ----------
        batch
            The raw batch from the data source.

        Returns
        -------
        object
            The model output. Ignored -- activations arrive through hooks --
            but returned so subclasses can reuse it.
        """

    def extract_provenance(self, batch: Any) -> dict[str, Any]:
        """Pull provenance fields out of an input batch.

        Parameters
        ----------
        batch
            The raw batch from the data source.

        Returns
        -------
        dict
            Keyword arguments forwarded to
            :class:`~saeflow.activation.batch.ActivationBatch`. Recognised keys
            are ``sample_ids``, ``token_ids``, ``attention_mask``,
            ``timesteps``, ``spatial_shape`` and ``metadata``.
        """
        if isinstance(batch, Mapping):
            provenance: dict[str, Any] = {}
            for key, field in (
                ("sample_ids", "sample_ids"),
                ("input_ids", "token_ids"),
                ("token_ids", "token_ids"),
                ("attention_mask", "attention_mask"),
                ("timesteps", "timesteps"),
            ):
                value = batch.get(key)
                if isinstance(value, Tensor):
                    provenance.setdefault(field, value)
            return provenance
        return {}

    # -- forward -----------------------------------------------------------

    def forward(self, batch: Any) -> dict[str, ActivationBatch]:
        """Run the backbone and return one activation batch per hook.

        Parameters
        ----------
        batch
            The raw batch from the data source.

        Returns
        -------
        dict of str to ActivationBatch
            Captured activations, keyed by hook name.
        """
        context = torch.no_grad() if self.frozen else torch.enable_grad()
        with context, self._hook_manager.capture() as captured:
            self.run_model(batch)

        provenance = self.extract_provenance(batch)
        out: dict[str, ActivationBatch] = {}
        for hook in self._hook_points:
            values = self._orient(hook, captured[hook.name])
            self._d_model[hook.name] = int(values.shape[-1])
            out[hook.name] = ActivationBatch(
                values=values,
                hook_name=hook.name,
                **self._matching_provenance(hook.name, values, provenance),
            )
        return out

    def _orient(self, hook: HookPoint, values: Tensor) -> Tensor:
        """Move the declared channel axis last, warning if one is clearly needed."""
        if hook.channel_dim is not None:
            return values.movedim(hook.channel_dim, -1).contiguous()
        if values.ndim == 4 and hook.name not in self._warned:
            self._warned.add(hook.name)
            _log.warning(
                "hook %r captured a 4-D tensor %s and no channel_dim was declared, so "
                "d_model is being read as %d -- the last axis. For a convolutional tap "
                "that axis is image width, not the model dimension. Set "
                "HookPoint(channel_dim=1) if this is (batch, channels, height, width).",
                hook.name,
                tuple(values.shape),
                values.shape[-1],
            )
        return values

    def _matching_provenance(
        self, hook_name: str, values: Tensor, provenance: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Keep only provenance whose shape actually describes ``values``.

        A tap whose leading dimensions differ from the input token grid -- a
        vision tower beside a text stream, an encoder-decoder's decoder, a fused
        mixture-of-experts layer -- would otherwise be labelled with another
        stream's tokens, and nothing downstream could tell.
        """
        sample_level = {"sample_ids", "timesteps"}
        positions = tuple(values.shape[:-1])
        kept: dict[str, Any] = {}
        dropped: list[str] = []
        for key, item in provenance.items():
            if not isinstance(item, Tensor):
                kept[key] = item
                continue
            matches = (
                item.shape[:1] == positions[:1]
                if key in sample_level
                else tuple(item.shape) == positions
            )
            if matches:
                kept[key] = item
            else:
                dropped.append(f"{key}{tuple(item.shape)}")
        if dropped and (hook_name, tuple(dropped)) not in self._warned_provenance:
            self._warned_provenance.add((hook_name, tuple(dropped)))
            _log.warning(
                "hook %r produced activations of shape %s; dropping provenance that does "
                "not describe them: %s. Attaching it would label these activations with "
                "another stream's tokens.",
                hook_name,
                tuple(values.shape),
                ", ".join(dropped),
            )
        return kept

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(model={type(self.model).__name__}, "
            f"hooks={list(self.hook_names)}, device={self.device}, frozen={self.frozen})"
        )
