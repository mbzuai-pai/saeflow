"""Per-consumer activation transforms.

Transforms are owned by the consumer, never by the router: two SAEs can read
the same raw activations through different normalisation, dtype, and token
selection. Every transform maps an :class:`~saeflow.activation.batch.ActivationBatch`
to a new one and must be free of in-place writes to the input tensor.

Transforms are :class:`torch.nn.Module` subclasses so their running statistics
participate in ``state_dict()`` and are therefore checkpointed and restored
with the rest of the trainer.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

import torch
from torch import Tensor, nn

from saeflow._internal.device import accumulator_dtype, resolve_dtype
from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger
from saeflow._internal.registry import Registry
from saeflow._internal.typing import DTypeLike
from saeflow.activation.batch import ActivationBatch

_log = get_logger(__name__)

__all__ = [
    "TRANSFORMS",
    "ActivationTransform",
    "CastDType",
    "Compose",
    "DropPositions",
    "Flatten",
    "Identity",
    "MeanCenter",
    "RunningStandardize",
    "ScaleToUnitNorm",
    "SelectValidTokens",
    "build_transform",
]

TRANSFORMS: Registry[type[ActivationTransform]] = Registry("transform")


class ActivationTransform(nn.Module):
    """Base class for activation transforms.

    Subclasses implement :meth:`forward`, taking and returning an
    :class:`~saeflow.activation.batch.ActivationBatch`. The input batch is
    shared with other consumers and must be treated as read-only.
    """

    def forward(self, batch: ActivationBatch) -> ActivationBatch:
        """Transform a batch.

        Parameters
        ----------
        batch
            The incoming batch. Must not be mutated.

        Returns
        -------
        ActivationBatch
            The transformed batch.
        """
        raise NotImplementedError

    def __call__(self, batch: ActivationBatch) -> ActivationBatch:  # pragma: no cover
        """Narrow ``nn.Module.__call__`` to the transform signature."""
        return super().__call__(batch)

    def apply_values(self, values: Tensor) -> Tensor:
        """Apply only the value-changing part of this transform to a row matrix.

        A transform generally does two things: it selects rows (flattening,
        dropping padding) and it changes values (scaling, casting). Splicing an
        SAE reconstruction back into a running model needs the second part
        alone, applied to activations whose shape must be preserved.

        Parameters
        ----------
        values
            A row matrix of shape ``(n, d_model)``.

        Returns
        -------
        torch.Tensor
            The transformed values. Row-selecting transforms return the input
            unchanged, which is the default.
        """
        return values

    def invert_values(self, values: Tensor) -> Tensor:
        """Map values back out of this transform's space.

        The inverse of :meth:`apply_values`. Without it a reconstruction learned
        in normalised space would be spliced back at the wrong scale, and the
        resulting loss-recovered score would be meaningless.

        Parameters
        ----------
        values
            A row matrix in the transform's value space.

        Returns
        -------
        torch.Tensor
            The values in the original activation space.
        """
        return values

    @property
    def is_stateful(self) -> bool:
        """Whether this transform carries statistics it updates as rows pass.

        A stateless transform gives the same output for a row no matter when the
        row arrived, which is what makes the producer's batch size inert. A
        transform estimating a running normalisation does not: the estimate
        applied to an early row reflects however many rows had gone through when
        it arrived, so regrouping the same rows into different producer batches
        moves the early scaling slightly. The autotuner reads this to decide
        whether ``data.batch_size`` is safe to search.
        """
        return False

    @property
    def selects_rows(self) -> bool:
        """Whether this transform can change how many rows come out.

        A data-dependent row count desynchronises replicas: each rank releases a
        different number of microbatches, so the gradient all-reduce inside
        :meth:`~saeflow.SAETrainer.train_step` no longer lines up and the ranks
        that ran out sit in a collective nobody else will reach. Transforms that
        only reshape or rescale return ``False``, which lets the trainer skip the
        extra reduction that keeps ragged replicas in lockstep.
        """
        return False


def _align_(module: nn.Module, names: Iterable[str], device: torch.device) -> None:
    """Move accumulator buffers onto ``device`` at the widest dtype it supports.

    Buffers are registered before the module knows where it will run, and MPS
    has no float64 at all, so a plain ``.to(device)`` would raise there. This
    re-registers each named float buffer at the device's accumulation dtype.
    """
    accumulate = accumulator_dtype(device)
    for name in names:
        buffer = module.get_buffer(name)
        if buffer.device != device or buffer.dtype != accumulate:
            module.register_buffer(name, buffer.to(device=device, dtype=accumulate))


@TRANSFORMS.register("identity")
class Identity(ActivationTransform):
    """Pass activations through unchanged."""

    def forward(self, batch: ActivationBatch) -> ActivationBatch:
        """Return ``batch`` unchanged."""
        return batch


@TRANSFORMS.register("compose")
class Compose(ActivationTransform):
    """Apply transforms left to right.

    Parameters
    ----------
    transforms
        The transforms to chain. An empty sequence behaves like
        :class:`Identity`.

    Examples
    --------
    >>> pipeline = Compose([SelectValidTokens(), ScaleToUnitNorm()])
    >>> isinstance(pipeline, ActivationTransform)
    True
    """

    def __init__(self, transforms: Iterable[ActivationTransform]) -> None:
        super().__init__()
        self.transforms = nn.ModuleList(list(transforms))

    @property
    def is_stateful(self) -> bool:
        """Whether any composed step carries running state."""
        return any(cast(ActivationTransform, t).is_stateful for t in self.transforms)

    @property
    def selects_rows(self) -> bool:
        """Whether any composed step can change the row count."""
        return any(cast(ActivationTransform, t).selects_rows for t in self.transforms)

    def forward(self, batch: ActivationBatch) -> ActivationBatch:
        """Apply each transform in order."""
        for transform in self.transforms:
            batch = transform(batch)
        return batch

    def apply_values(self, values: Tensor) -> Tensor:
        """Apply each component's value transform, in order."""
        for transform in self.transforms:
            values = cast(ActivationTransform, transform).apply_values(values)
        return values

    def invert_values(self, values: Tensor) -> Tensor:
        """Undo each component's value transform, in reverse order."""
        for transform in reversed(self.transforms):
            values = cast(ActivationTransform, transform).invert_values(values)
        return values

    def __repr__(self) -> str:
        inner = ", ".join(repr(t) for t in self.transforms)
        return f"Compose({inner})"


@TRANSFORMS.register("flatten")
class Flatten(ActivationTransform):
    """Collapse position dimensions into rows.

    Most SAEs train on a flat ``(n_rows, d_model)`` matrix; this is the
    transform that gets there while preserving per-row provenance.
    """

    def forward(self, batch: ActivationBatch) -> ActivationBatch:
        """Return the flattened batch."""
        return batch.flatten()


@TRANSFORMS.register("select_valid_tokens")
class SelectValidTokens(ActivationTransform):
    """Flatten and drop padded positions using ``attention_mask``.

    Parameters
    ----------
    drop_first
        Number of leading positions to drop before flattening, applied per
        sample. Set to ``1`` to discard the BOS token, whose activation norm is
        typically a large outlier in language models.
    drop_last
        Number of trailing positions to drop before flattening.
    """

    def __init__(self, *, drop_first: int = 0, drop_last: int = 0) -> None:
        super().__init__()
        if drop_first < 0 or drop_last < 0:
            raise ConfigError("drop_first and drop_last must be non-negative")
        self.drop_first = drop_first
        self.drop_last = drop_last

    @property
    def selects_rows(self) -> bool:
        """Row count depends on the mask, so it varies with the data."""
        return True

    def forward(self, batch: ActivationBatch) -> ActivationBatch:
        """Return the flat batch of real (non-padding) positions."""
        if (self.drop_first or self.drop_last) and batch.values.ndim >= 3:
            stop = batch.values.shape[1] - self.drop_last
            if stop <= self.drop_first:
                raise ConfigError(
                    f"drop_first={self.drop_first} and drop_last={self.drop_last} leave no "
                    f"positions for a sequence of length {batch.values.shape[1]}"
                )
            sl = slice(self.drop_first, stop)
            batch = batch.replace(
                values=batch.values[:, sl],
                token_ids=None if batch.token_ids is None else batch.token_ids[:, sl],
                attention_mask=(
                    None if batch.attention_mask is None else batch.attention_mask[:, sl]
                ),
            )
        return batch.valid_rows()

    def extra_repr(self) -> str:
        """Return the constructor arguments for ``repr``."""
        return f"drop_first={self.drop_first}, drop_last={self.drop_last}"


@TRANSFORMS.register("drop_positions")
class DropPositions(ActivationTransform):
    """Keep a slice of the position axis without consulting the mask.

    Parameters
    ----------
    start
        First position index to keep.
    stop
        Exclusive upper bound, or ``None`` for "until the end".
    """

    def __init__(self, start: int = 0, stop: int | None = None) -> None:
        super().__init__()
        self.start = start
        self.stop = stop

    @property
    def selects_rows(self) -> bool:
        """Row count depends on the mask, so it varies with the data."""
        return True

    def forward(self, batch: ActivationBatch) -> ActivationBatch:
        """Return the batch restricted to the configured position slice."""
        if batch.values.ndim < 3:
            return batch
        sl = slice(self.start, self.stop)
        return batch.replace(
            values=batch.values[:, sl],
            token_ids=None if batch.token_ids is None else batch.token_ids[:, sl],
            attention_mask=(None if batch.attention_mask is None else batch.attention_mask[:, sl]),
        )

    def extra_repr(self) -> str:
        """Return the constructor arguments for ``repr``."""
        return f"start={self.start}, stop={self.stop}"


@TRANSFORMS.register("cast_dtype")
class CastDType(ActivationTransform):
    """Cast activations to a target floating dtype.

    Parameters
    ----------
    dtype
        Target dtype, either a :class:`torch.dtype` or a name such as
        ``"bfloat16"``.
    """

    def __init__(self, dtype: DTypeLike) -> None:
        super().__init__()
        self.dtype = resolve_dtype(dtype)

    def forward(self, batch: ActivationBatch) -> ActivationBatch:
        """Return the batch cast to ``dtype``."""
        if batch.values.dtype == self.dtype:
            return batch
        return batch.replace(values=batch.values.to(self.dtype))

    def apply_values(self, values: Tensor) -> Tensor:
        """Cast the values."""
        return values.to(self.dtype)

    def extra_repr(self) -> str:
        """Return the constructor arguments for ``repr``."""
        return f"dtype={self.dtype}"


@TRANSFORMS.register("scale_to_unit_norm")
class ScaleToUnitNorm(ActivationTransform):
    """Rescale activations so the mean row norm matches a target.

    This is the standard SAE preprocessing step that makes sparsity
    coefficients transferable across layers and models: activations are scaled
    by a single scalar so that ``E[||x||_2] == target``. Following Bricken et
    al. (2023) the default target is ``sqrt(d_model)``.

    Parameters
    ----------
    target_norm
        Desired mean L2 norm, or ``None`` for ``sqrt(d_model)``.
    eps
        Numerical floor for the measured norm.

    Notes
    -----
    The scale is estimated from a running *sum* of row norms and a running row
    count, not from an exponential moving average. Sums and counts are additive,
    so the estimate is a function of the rows seen and not of how those rows were
    grouped into batches -- which is what makes :attr:`~saeflow.ExecutionPlan`
    knobs like ``data.batch_size`` inert with respect to training results. An EMA
    updated once per batch is not: it would make the producer's batch size a
    silent hyperparameter.

    The estimate is frozen once :meth:`torch.nn.Module.eval` is active, and the
    accumulators live in buffers, so they are saved and restored by checkpoints.
    """

    scale: Tensor
    norm_sum: Tensor
    row_count: Tensor

    def __init__(self, target_norm: float | None = None, *, eps: float = 1e-8) -> None:
        super().__init__()
        self.target_norm = target_norm
        self.eps = eps
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("norm_sum", torch.zeros((), dtype=torch.float64))
        self.register_buffer("row_count", torch.zeros((), dtype=torch.long))

    @property
    def is_stateful(self) -> bool:
        """``True``: the estimate depends on how many rows have been seen."""
        return True

    def forward(self, batch: ActivationBatch) -> ActivationBatch:
        """Return the batch rescaled to the target mean norm."""
        values = batch.values
        target = self.target_norm if self.target_norm is not None else math.sqrt(batch.d_model)
        if self.training:
            with torch.no_grad():
                norms = values.detach().reshape(-1, batch.d_model).float().norm(dim=-1)
                _align_(self, ("norm_sum",), norms.device)
                self.row_count = self.row_count.to(norms.device)
                self.norm_sum += norms.to(self.norm_sum.dtype).sum()
                self.row_count += norms.numel()
                mean_norm = (self.norm_sum / self.row_count.clamp_min(1)).clamp_min(self.eps)
                self.scale = (target / mean_norm).to(self.scale.dtype)
        scale = self.scale.to(device=values.device, dtype=values.dtype)
        return batch.replace(values=values * scale)

    def apply_values(self, values: Tensor) -> Tensor:
        """Multiply by the learned scale."""
        return values * self.scale.to(values.device, values.dtype)

    def invert_values(self, values: Tensor) -> Tensor:
        """Divide by the learned scale."""
        return values / self.scale.to(values.device, values.dtype).clamp_min(self.eps)

    def extra_repr(self) -> str:
        """Return the constructor arguments for ``repr``."""
        return f"target_norm={self.target_norm}"


@TRANSFORMS.register("running_standardize")
class RunningStandardize(ActivationTransform):
    """Standardise activations with running per-feature mean and variance.

    Parameters
    ----------
    d_model
        Width of the activation vectors.
    center
        Subtract the running mean.
    scale
        Divide by the running standard deviation.
    eps
        Variance floor.

    Notes
    -----
    The statistics are merged with Chan's parallel algorithm rather than tracked
    with an exponential moving average, so they depend on the rows seen and not
    on how those rows were grouped into batches. See :class:`ScaleToUnitNorm` for
    why that matters.
    """

    running_mean: Tensor
    running_m2: Tensor
    row_count: Tensor

    def __init__(
        self,
        d_model: int,
        *,
        center: bool = True,
        scale: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.center = center
        self.scale = scale
        self.eps = eps
        self.register_buffer("running_mean", torch.zeros(d_model, dtype=torch.float64))
        self.register_buffer("running_m2", torch.zeros(d_model, dtype=torch.float64))
        self.register_buffer("row_count", torch.zeros((), dtype=torch.long))

    @property
    def running_var(self) -> Tensor:
        """Return the running per-feature variance."""
        count = max(int(self.row_count), 1)
        return (self.running_m2 / count).clamp_min(0.0)

    @property
    def is_stateful(self) -> bool:
        """``True``: the estimate depends on how many rows have been seen."""
        return True

    def forward(self, batch: ActivationBatch) -> ActivationBatch:
        """Return the standardised batch."""
        values = batch.values
        flat = values.detach().reshape(-1, self.d_model)
        if self.training and flat.numel():
            with torch.no_grad():
                _align_(self, ("running_mean", "running_m2"), flat.device)
                self.row_count = self.row_count.to(flat.device)
                chunk = flat.to(self.running_mean.dtype)
                n = chunk.shape[0]
                count = int(self.row_count)
                total = count + n
                delta = chunk.mean(dim=0) - self.running_mean
                self.running_mean += delta * (n / total)
                self.running_m2 += chunk.var(dim=0, unbiased=False) * n + delta.square() * (
                    count * n / total
                )
                self.row_count += n
        return batch.replace(values=self.apply_values(values))

    def _std(self, values: Tensor) -> Tensor:
        return (self.running_var + self.eps).sqrt().to(values.device, values.dtype)

    def _mean(self, values: Tensor) -> Tensor:
        return self.running_mean.to(values.device, values.dtype)

    def apply_values(self, values: Tensor) -> Tensor:
        """Centre and scale by the running statistics."""
        if self.center:
            values = values - self._mean(values)
        if self.scale:
            values = values / self._std(values)
        return values

    def invert_values(self, values: Tensor) -> Tensor:
        """Undo the centring and scaling."""
        if self.scale:
            values = values * self._std(values)
        if self.center:
            values = values + self._mean(values)
        return values

    def extra_repr(self) -> str:
        """Return the constructor arguments for ``repr``."""
        return f"d_model={self.d_model}, center={self.center}, scale={self.scale}"


def build_transform(
    spec: ActivationTransform | str | Mapping[str, Any] | Sequence[Any] | None,
) -> ActivationTransform:
    """Build a transform from a configuration value.

    Parameters
    ----------
    spec
        One of: an existing transform (returned as-is), ``None`` (yields
        :class:`Identity`), a registered name, a mapping with a ``"name"`` key
        plus keyword arguments, or a sequence of any of those (yields
        :class:`Compose`).

    Returns
    -------
    ActivationTransform
        The constructed transform.

    Examples
    --------
    >>> build_transform("flatten")
    Flatten()
    >>> build_transform([{"name": "cast_dtype", "dtype": "float32"}])
    Compose(CastDType(dtype=torch.float32))
    """
    if spec is None:
        return Identity()
    if isinstance(spec, ActivationTransform):
        return spec
    if isinstance(spec, str):
        return TRANSFORMS.get(spec)()
    if isinstance(spec, Mapping):
        kwargs = dict(spec)
        name = kwargs.pop("name", None) or kwargs.pop("type", None)
        if name is None:
            raise ConfigError(f"transform spec {spec!r} needs a 'name' key")
        return TRANSFORMS.get(str(name))(**kwargs)
    if isinstance(spec, Sequence):
        return Compose([build_transform(item) for item in spec])
    raise ConfigError(f"cannot build a transform from {spec!r}")


@TRANSFORMS.register("mean_center")
class MeanCenter(ActivationTransform):
    """Subtract a fixed centre, fitted once from the first rows seen.

    :class:`RunningStandardize` with ``center=True, scale=False`` already
    subtracts a running mean. This is for the other case: a centre that is
    estimated once, from a calibration sample, and then held fixed -- and that
    may be the **geometric median** rather than the mean.

    The geometric median is the point minimising total distance to the sample,
    so unlike the mean it is not dragged by a handful of enormous activations.
    Diffusion residual streams have those, which is why the estimate matters.

    It cannot be accumulated in closed form the way a mean can, so it is fitted
    once over exactly ``calibration_rows`` rows and then frozen. Cutting at an
    exact row count rather than at a batch boundary is what keeps the result
    independent of how rows were grouped into batches.

    Parameters
    ----------
    d_model
        Width of the activation vectors.
    estimator
        ``"geometric_median"`` (default) or ``"mean"``.
    calibration_rows
        Rows to fit on. Until that many have been seen the transform is a
        pass-through, and it says so once when it fits. The sample is held in
        host memory until then, at ``4 * calibration_rows * d_model`` bytes --
        88 MB at the default width of a diffusion transformer, and 880 MB if you
        raise this tenfold, per transform. Twenty thousand rows already pin the
        centre to a small fraction of the activation scale.
    max_iter, tol
        Weiszfeld iteration budget and relative convergence tolerance.

    Notes
    -----
    Centring is invertible and does not change what the autoencoder can
    represent, only where its input sits. The decoder bias absorbs the offset,
    so reconstructions remain comparable to uncentred runs.
    """

    center: Tensor
    row_count: Tensor

    def __init__(
        self,
        d_model: int,
        *,
        estimator: str = "geometric_median",
        calibration_rows: int = 20_000,
        max_iter: int = 128,
        tol: float = 1e-5,
    ) -> None:
        super().__init__()
        if estimator not in ("mean", "geometric_median"):
            raise ConfigError(f"estimator must be 'mean' or 'geometric_median', got {estimator!r}")
        if calibration_rows < 1:
            raise ConfigError(f"calibration_rows must be >= 1, got {calibration_rows}")
        self.d_model = d_model
        self.estimator = estimator
        self.calibration_rows = calibration_rows
        self.max_iter = max_iter
        self.tol = tol
        self.register_buffer("center", torch.zeros(d_model, dtype=torch.float64))
        self.register_buffer("row_count", torch.zeros((), dtype=torch.long))
        self._sample: list[Tensor] = []

    @property
    def fitted(self) -> bool:
        """Whether the centre has been estimated and frozen."""
        return int(self.row_count) >= self.calibration_rows

    @property
    def is_stateful(self) -> bool:
        """``True`` until fitted: the centre depends on the rows seen so far."""
        return not self.fitted

    def forward(self, batch: ActivationBatch) -> ActivationBatch:
        """Collect calibration rows if still fitting, then centre the batch."""
        if self.training and not self.fitted:
            with torch.no_grad():
                self._collect(batch.values.detach().reshape(-1, self.d_model))
        return batch.replace(values=self.apply_values(batch.values))

    def _collect(self, flat: Tensor) -> None:
        wanted = self.calibration_rows - int(self.row_count)
        take = flat[:wanted]
        # float32 on the host: the sample is only an input to the estimate, and
        # float64 doubles a buffer that is already the largest thing here.
        self._sample.append(take.float().cpu())
        self.row_count += take.shape[0]
        if self.fitted:
            self._fit(torch.cat(self._sample))
            self._sample.clear()

    def _fit(self, sample: Tensor) -> None:
        # The iteration itself runs in float64: it divides by distances that go
        # to zero as it converges.
        sample = sample.to(torch.float64)
        center = sample.mean(dim=0)
        if self.estimator == "geometric_median":
            for _ in range(self.max_iter):
                weights = sample.sub(center).norm(dim=1).clamp_min(1e-12).reciprocal()
                update = (weights @ sample) / weights.sum()
                shift = (update - center).norm()
                center = update
                if shift <= self.tol * center.norm().clamp_min(1.0):
                    break
        self.register_buffer("center", center)
        _log.info(
            "mean_center fitted a %s over %d rows (norm %.4g)",
            self.estimator,
            self.calibration_rows,
            float(center.norm()),
        )

    def apply_values(self, values: Tensor) -> Tensor:
        """Subtract the fitted centre."""
        return values - self.center.to(values.device, values.dtype)

    def invert_values(self, values: Tensor) -> Tensor:
        """Add the centre back."""
        return values + self.center.to(values.device, values.dtype)
