"""Activation containers and hook specifications.

An :class:`ActivationBatch` is the single currency of the runtime: backbones
produce them, the router fans them out, and consumers turn them into training
rows. Batches are frozen and carry provenance (which sample, which token,
which diffusion timestep) so that downstream research code can relate a feature
back to the input that produced it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from math import prod
from typing import Any, Literal

import torch
from torch import Tensor

from saeflow._internal.device import accumulator_dtype, resolve_dtype
from saeflow._internal.errors import ShapeError
from saeflow._internal.typing import DeviceLike, DTypeLike

__all__ = ["ActivationBatch", "HookPoint", "checksums_equal"]

CaptureSite = Literal["input", "output", "delta"]
#: What to keep when one hook fires several times in a single capture.
Reduction = Literal["last", "concat"]


@dataclass(frozen=True, slots=True)
class HookPoint:
    """A named tap into a backbone module.

    Parameters
    ----------
    name
        Logical, stable name for the tap. It is the key used by consumers to
        subscribe and by checkpoints to identify a stream, so prefer something
        durable (``"resid_post_12"``) over a raw module path.
    module
        Dotted attribute path of the module to hook, relative to the backbone's
        root module (for example ``"model.layers.12"``). An empty string taps
        the root module itself.
    site
        Whether to capture the module's ``"output"`` (default), its ``"input"``,
        or ``"delta"`` -- the output minus the input, which for a residual block
        is the update that block contributes rather than the stream it sits on.
    reduce
        What to keep when the module fires more than once inside one capture, as
        it does in a sampling loop. ``"concat"`` keeps every firing, joined along
        the leading dimension; ``"last"`` keeps only the final one. ``None``, the
        default, declares that exactly one firing is expected and raises if more
        arrive -- silently discarding activations the backbone paid to compute is
        the one outcome nobody wants.
    input_index
        For ``site="delta"``, which element of the inputs tuple is the residual
        stream. Defaults to the first.
    index
        When the captured value is a tuple or list, the element to keep.
        Ignored when the module returns a bare tensor, so one hook definition
        survives a library changing its layer return type -- transformers 4.x
        decoder layers return ``(hidden, ...)`` while 5.x returns the tensor
        directly.
    key
        When the captured value is a mapping, the key to keep. Mutually
        exclusive with ``index``.
    channel_dim
        Which axis carries the model dimension, for captures that are not
        ``(..., d_model)``. A convolutional tap is ``(batch, channels, height,
        width)``, where the last axis is image width, not width of the
        representation -- set ``channel_dim=1`` and the axis is moved last
        before the batch is built. ``None`` means the last axis already is the
        model dimension.

    Examples
    --------
    >>> HookPoint(name="resid_post_6", module="model.layers.6").name
    'resid_post_6'
    """

    name: str
    module: str
    # Everything past the tap's identity is keyword-only: a five-positional
    # HookPoint("resid", "layers.8", "input", 0, 2) is unreadable at the call
    # site and silently reorderable.
    _: KW_ONLY
    site: CaptureSite = "output"
    reduce: Reduction | None = None
    input_index: int | None = None
    index: int | None = None
    key: str | None = None
    channel_dim: int | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("HookPoint.name must be a non-empty string")
        if self.index is not None and self.key is not None:
            raise ValueError(f"HookPoint {self.name!r}: set at most one of 'index' and 'key'")
        if self.site not in ("input", "output", "delta"):
            raise ValueError(
                f"HookPoint {self.name!r}: site must be 'input', 'output' or 'delta', "
                f"got {self.site!r}"
            )
        if self.reduce is not None and self.reduce not in ("last", "concat"):
            raise ValueError(
                f"HookPoint {self.name!r}: reduce must be 'last', 'concat' or None, "
                f"got {self.reduce!r}"
            )
        if self.input_index is not None and self.site != "delta":
            raise ValueError(f"HookPoint {self.name!r}: input_index only applies to site='delta'")

    @classmethod
    def parse(cls, spec: str | HookPoint | Mapping[str, Any]) -> HookPoint:
        """Build a :class:`HookPoint` from a loose specification.

        Parameters
        ----------
        spec
            Either an existing :class:`HookPoint`, a mapping of field values, or
            a string. A bare string is interpreted as a module path and reused
            as the hook name; ``"name=module.path"`` names it explicitly.

        Returns
        -------
        HookPoint
            The parsed hook point.
        """
        if isinstance(spec, HookPoint):
            return spec
        if isinstance(spec, Mapping):
            return cls(**dict(spec))
        if "=" in spec:
            name, module = spec.split("=", 1)
            return cls(name=name.strip(), module=module.strip())
        return cls(name=spec.strip(), module=spec.strip())


@dataclass(frozen=True, slots=True)
class ActivationBatch:
    """An immutable batch of activations captured at one hook point.

    The last dimension of ``values`` is always the model width; every
    leading dimension is a position dimension (batch, token, patch, ...).
    Provenance fields are optional and are preserved through transforms
    whenever the transform can define them.

    Parameters
    ----------
    values
        Activation tensor of shape ``(..., d_model)``.
    hook_name
        The ``HookPoint.name`` this batch was captured at.
    uid
        Monotonically increasing sequence number assigned by the producer, used
        by the router to prove that every consumer sees every batch exactly
        once. ``-1`` marks a batch that has not entered a runtime.
    sample_ids
        Global dataset index of each sample, shape ``(batch,)`` or ``(n_rows,)``
        once flattened.
    token_ids
        Token ids aligned with the position dimensions, for LM backbones.
    attention_mask
        ``1`` for real positions and ``0`` for padding, aligned with the
        position dimensions.
    timesteps
        Diffusion timestep per sample, for DiT backbones.
    spatial_shape
        ``(height, width)`` of the patch grid, for image backbones.
    metadata
        Free-form extra provenance. Kept as a plain mapping and copied by
        reference; treat its contents as read-only.

    Notes
    -----
    The dataclass is frozen, but PyTorch tensors are not. Consumers must treat
    ``values`` as read-only and never apply in-place operations to it --
    the same tensor object is shared by every consumer subscribed to the hook.
    :func:`saeflow._internal.flags.set_strict` turns on router-side checks that
    catch violations of this rule.
    """

    values: Tensor
    hook_name: str
    _: KW_ONLY
    uid: int = -1
    sample_ids: Tensor | None = None
    token_ids: Tensor | None = None
    attention_mask: Tensor | None = None
    timesteps: Tensor | None = None
    spatial_shape: tuple[int, int] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.values.ndim < 2:
            raise ShapeError(
                f"activation values for hook {self.hook_name!r} must have at least 2 dims "
                f"(..., d_model), got shape {tuple(self.values.shape)}"
            )

    # -- basic properties -------------------------------------------------

    @property
    def d_model(self) -> int:
        """Width of the activation vectors (size of the last dimension)."""
        return int(self.values.shape[-1])

    @property
    def num_rows(self) -> int:
        """Number of activation vectors, i.e. the product of the leading dims."""
        return int(prod(self.values.shape[:-1]))

    @property
    def position_shape(self) -> tuple[int, ...]:
        """The leading (position) dimensions of ``values``."""
        return tuple(int(s) for s in self.values.shape[:-1])

    @property
    def is_flat(self) -> bool:
        """Whether ``values`` is already a two-dimensional row matrix."""
        return self.values.ndim == 2

    @property
    def device(self) -> torch.device:
        """Device of ``values``."""
        return self.values.device

    @property
    def dtype(self) -> torch.dtype:
        """Dtype of ``values``."""
        return self.values.dtype

    # -- functional updates -----------------------------------------------

    def replace(self, **changes: Any) -> ActivationBatch:
        """Return a copy with the given fields replaced.

        Parameters
        ----------
        **changes
            Field values to override.

        Returns
        -------
        ActivationBatch
            A new batch; the original is untouched.
        """
        return dataclasses.replace(self, **changes)

    def to(
        self,
        device: DeviceLike | None = None,
        dtype: DTypeLike | None = None,
        *,
        non_blocking: bool = False,
    ) -> ActivationBatch:
        """Move and/or cast the batch.

        Only ``values`` is cast; provenance tensors keep their dtype and
        are moved to ``device`` if one is given.

        Parameters
        ----------
        device
            Target device, or ``None`` to keep the current one.
        dtype
            Target floating dtype for ``values``, or ``None`` to keep it.
        non_blocking
            Passed through to :meth:`torch.Tensor.to`.

        Returns
        -------
        ActivationBatch
            The moved/cast batch.
        """
        if device is None and dtype is None:
            return self

        def _move(t: Tensor | None) -> Tensor | None:
            if t is None:
                return None
            return t.to(device=device, non_blocking=non_blocking) if device is not None else t

        values = self.values.to(
            device=device,
            dtype=None if dtype is None else resolve_dtype(dtype),
            non_blocking=non_blocking,
        )
        return self.replace(
            values=values,
            sample_ids=_move(self.sample_ids),
            token_ids=_move(self.token_ids),
            attention_mask=_move(self.attention_mask),
            timesteps=_move(self.timesteps),
        )

    def detach(self) -> ActivationBatch:
        """Return a copy whose ``values`` are detached from autograd."""
        if not self.values.requires_grad:
            return self
        return self.replace(values=self.values.detach())

    def clone(self) -> ActivationBatch:
        """Return a copy with a freshly allocated ``values`` tensor."""
        return self.replace(values=self.values.clone())

    # -- row views ---------------------------------------------------------

    def flatten(self) -> ActivationBatch:
        """Collapse every position dimension into a single row dimension.

        Provenance is broadcast so that each of the ``n_rows`` output rows keeps
        the sample-level metadata of the sample it came from.

        Returns
        -------
        ActivationBatch
            A batch whose ``values`` has shape ``(n_rows, d_model)``.
        """
        if self.is_flat:
            return self

        pos = self.position_shape
        n_rows = int(prod(pos))
        per_sample = n_rows // pos[0] if pos and pos[0] else 1

        def _expand_sample_level(name: str, t: Tensor | None) -> Tensor | None:
            # A sample-level tensor has one entry per leading-dim-0 element and
            # must be repeated once per position within that sample.
            if t is None:
                return None
            if t.shape[:1] == (pos[0],):
                return t.repeat_interleave(per_sample, dim=0)
            if t.numel() == n_rows:
                return t.reshape(-1)
            raise ShapeError(
                f"{name} of shape {tuple(t.shape)} does not describe activations of shape "
                f"{tuple(self.values.shape)} on hook {self.hook_name!r}. Silently keeping it "
                "would attach one stream's provenance to another's activations."
            )

        def _flatten_position_level(name: str, t: Tensor | None) -> Tensor | None:
            if t is None:
                return None
            if t.numel() == n_rows:
                return t.reshape(-1)
            raise ShapeError(
                f"{name} of shape {tuple(t.shape)} does not describe activations of shape "
                f"{tuple(self.values.shape)} on hook {self.hook_name!r} ({n_rows} rows). "
                "This happens when a tap's leading dimensions differ from the input token "
                "grid -- an encoder-decoder's decoder, a vision tower in a multimodal model, "
                "or a fused mixture-of-experts layer. Drop the mismatched provenance at the "
                "backbone, or tap somewhere whose shape matches."
            )

        return self.replace(
            values=self.values.reshape(n_rows, self.d_model),
            sample_ids=_expand_sample_level("sample_ids", self.sample_ids),
            timesteps=_expand_sample_level("timesteps", self.timesteps),
            token_ids=_flatten_position_level("token_ids", self.token_ids),
            attention_mask=_flatten_position_level("attention_mask", self.attention_mask),
        )

    def select(self, index: Tensor) -> ActivationBatch:
        """Select rows from a flattened batch.

        Parameters
        ----------
        index
            A boolean mask of shape ``(n_rows,)`` or an integer index tensor.

        Returns
        -------
        ActivationBatch
            A batch containing only the selected rows.

        Raises
        ------
        ShapeError
            If the batch has not been flattened yet.
        """
        if not self.is_flat:
            raise ShapeError(
                "select() requires a flattened batch; call flatten() first "
                f"(got shape {tuple(self.values.shape)})"
            )

        def _take(t: Tensor | None) -> Tensor | None:
            if t is None or t.shape[:1] != self.values.shape[:1]:
                return t
            return t[index]

        return self.replace(
            values=self.values[index],
            sample_ids=_take(self.sample_ids),
            token_ids=_take(self.token_ids),
            attention_mask=_take(self.attention_mask),
            timesteps=_take(self.timesteps),
        )

    def valid_rows(self) -> ActivationBatch:
        """Flatten and drop padded positions.

        Returns
        -------
        ActivationBatch
            A flat batch containing only positions whose
            ``attention_mask`` entry is non-zero. When no mask is present
            every row is kept.

        Raises
        ------
        ShapeError
            If the mask does not cover the produced rows. Training on padding
            silently is worse than failing.
        """
        flat = self.flatten()
        if flat.attention_mask is None:
            return flat
        mask = flat.attention_mask
        if mask.shape[0] != flat.values.shape[0]:
            raise ShapeError(
                f"attention_mask covers {mask.shape[0]} positions but hook "
                f"{self.hook_name!r} produced {flat.values.shape[0]} rows. Returning the "
                "unmasked batch would train on padding without saying so."
            )
        return flat.select(mask.to(torch.bool))

    # -- invariant support -------------------------------------------------

    def checksum(self) -> tuple[float, ...]:
        """Return a cheap order-sensitive fingerprint of ``values``.

        Used by strict mode to detect a consumer mutating shared activation
        memory. Both components are fused reductions -- one a plain sum, one a
        matrix-vector product through BLAS -- so the fingerprint allocates
        nothing of the payload's size. The obvious implementation, casting the
        whole tensor to float64 and multiplying by a full-length ``arange``,
        allocates two payload-sized temporaries *per consumer* and comes to
        dominate the step it is supposed to be checking.

        The bilinear term is what makes it sensitive to reordering. A plain sum
        is not, and neither is a sum weighted by row or by column alone: an
        in-place shuffle preserves all three. Weighting by row *and* column does
        not. Two different tensors can still collide in principle; this is a
        debugging aid, not a cryptographic digest.

        Compare with :func:`checksums_equal` rather than ``==``: one NaN
        activation makes every component NaN, and ``nan != nan`` would report an
        untouched buffer as mutated.

        Returns
        -------
        tuple of float
            ``(sum, position-weighted bilinear form)``.
        """
        with torch.no_grad():
            values = self.values.detach()
            flat = values.reshape(-1)
            accumulate = accumulator_dtype(flat.device)
            total = float(flat.sum(dtype=accumulate))
            if flat.numel() == 0:
                return (total, 0.0)
            width = values.shape[-1] if values.ndim else 1
            matrix = flat.reshape(-1, width)
            rows = torch.arange(1, matrix.shape[0] + 1, device=matrix.device, dtype=matrix.dtype)
            columns = torch.arange(1, width + 1, device=matrix.device, dtype=accumulate)
            return (total, float((rows @ matrix).to(accumulate) @ columns))

    def __repr__(self) -> str:
        extras = [
            name
            for name in ("sample_ids", "token_ids", "attention_mask", "timesteps")
            if getattr(self, name) is not None
        ]
        return (
            f"ActivationBatch(hook={self.hook_name!r}, uid={self.uid}, "
            f"shape={tuple(self.values.shape)}, dtype={self.values.dtype}, "
            f"device={self.values.device}, provenance={extras})"
        )


def checksums_equal(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
    """Compare two :meth:`ActivationBatch.checksum` results, NaN included.

    A NaN anywhere in the activations makes every component NaN, and ``nan``
    never equals itself, so a plain ``!=`` reports an untouched buffer as
    mutated. In a bf16 language-model run the first NaN activation is a routine
    event; diagnosing it as consumer corruption sends the reader somewhere else
    entirely.

    Examples
    --------
    >>> checksums_equal((float("nan"), 1.0), (float("nan"), 1.0))
    True
    >>> checksums_equal((1.0, 2.0), (1.0, 3.0))
    False
    """
    return len(left) == len(right) and all(
        a == b or (a != a and b != b) for a, b in zip(left, right, strict=True)
    )
