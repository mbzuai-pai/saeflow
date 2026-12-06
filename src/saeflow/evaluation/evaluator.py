"""Evaluation scheduling, data collection, and failure isolation.

An evaluator decides *when* to measure and *what data* to measure on; the
numbers themselves come from :mod:`saeflow.evaluation.metrics` or from
arbitrary user code. Two properties are enforced here rather than left to
convention:

* evaluation cannot change training results -- gradients are off, module modes
  and RNG state are restored, and in strict mode parameter mutation is
  detected and reported;
* an evaluator that raises cannot stop a run -- the exception is captured in
  the report and training continues.
"""

from __future__ import annotations

import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from saeflow._internal.device import accumulator_dtype, resolve_optional_device
from saeflow._internal.errors import ConfigError, EvaluationError
from saeflow._internal.logging_utils import get_logger
from saeflow._internal.seed import get_rng_state, set_rng_state
from saeflow.evaluation.metrics import Metric, MetricInput, build_metric, default_metrics

if TYPE_CHECKING:  # pragma: no cover
    from saeflow.backbone.base import BackboneAdapter
    from saeflow.sae.base import SAE
    from saeflow.training.stats import FeatureStatistics

__all__ = [
    "EvalContext",
    "EvalHoldout",
    "EvaluationReport",
    "EvaluationSuite",
    "Evaluator",
    "FunctionEvaluator",
    "MetricEvaluator",
    "build_evaluator",
    "evaluator",
]

_log = get_logger(__name__)


class EvalHoldout:
    """A bounded reservoir of recent activation rows used for evaluation.

    Rows are *copied* into the holdout, never diverted from training, so
    turning evaluation on or off cannot change what the SAE is trained on.

    Parameters
    ----------
    capacity
        Maximum rows retained.
    every
        Capture from one training microbatch every ``every`` steps.
    device
        Device the holdout lives on. ``None`` keeps rows where they arrive;
        ``"cpu"`` frees accelerator memory at the cost of a transfer per
        evaluation.

    Notes
    -----
    This is a *recent-activations* monitor set, not an i.i.d. held-out split:
    it is drawn from the same stream the SAE trains on. Metrics computed on it
    track reconstruction quality over time faithfully but are not a
    generalisation estimate. Supply your own batches to
    :class:`EvalContext` when a true holdout is needed.
    """

    def __init__(
        self,
        capacity: int = 8192,
        *,
        every: int = 50,
        device: torch.device | str | None = None,
    ) -> None:
        if capacity < 1 or every < 1:
            raise ConfigError("capacity and every must both be >= 1")
        self.capacity = capacity
        self.every = every
        self.device = resolve_optional_device(device)
        # A fixed ring, allocated once on first capture. Reallocating per
        # capture would churn the allocator for the whole life of a run.
        self._ring: Tensor | None = None
        self._position = 0
        self._filled = 0

    @torch.no_grad()
    def maybe_capture(self, x: Tensor, *, step: int) -> None:
        """Copy rows from ``x`` into the reservoir if this step is a capture step.

        Parameters
        ----------
        x
            The current training microbatch, shape ``(n, d_model)``.
        step
            Current optimizer step.
        """
        if step % self.every != 0:
            return
        rows = x.detach()
        if self.device is not None:
            rows = rows.to(self.device)
        rows = rows[-self.capacity :]
        # Reallocate if the incoming rows no longer match the ring: a transform
        # that changes dtype or width mid-run is legal, and silently failing an
        # assignment here would be a confusing place to discover it.
        if (
            self._ring is None
            or self._ring.shape[-1] != rows.shape[-1]
            or self._ring.dtype != rows.dtype
            or self._ring.device != rows.device
        ):
            self._ring = torch.empty(
                (self.capacity, rows.shape[-1]), dtype=rows.dtype, device=rows.device
            )
            self._position = 0
            self._filled = 0
        taken = int(rows.shape[0])
        end = self._position + taken
        if end <= self.capacity:
            self._ring[self._position : end] = rows
        else:
            split = self.capacity - self._position
            self._ring[self._position :] = rows[:split]
            self._ring[: end - self.capacity] = rows[split:]
        self._position = end % self.capacity
        self._filled = min(self.capacity, self._filled + taken)

    def batches(self, batch_size: int = 4096) -> list[Tensor]:
        """Return the reservoir split into batches.

        Parameters
        ----------
        batch_size
            Maximum rows per returned batch.

        Returns
        -------
        list of torch.Tensor
            The held rows, or an empty list if nothing has been captured.
        """
        if self._ring is None or self._filled == 0:
            return []
        if self._filled < self.capacity:
            return list(torch.split(self._ring[: self._filled], batch_size))
        # A full ring wraps; the two segments are returned separately rather
        # than concatenated, since metrics average over batches by row count.
        segments = [self._ring[self._position :], self._ring[: self._position]]
        out: list[Tensor] = []
        for segment in segments:
            if segment.shape[0]:
                out.extend(torch.split(segment, batch_size))
        return out

    @property
    def num_rows(self) -> int:
        """Rows currently held."""
        return self._filled

    def __repr__(self) -> str:
        return f"EvalHoldout(capacity={self.capacity}, every={self.every}, rows={self.num_rows})"


@dataclass(slots=True)
class EvalContext:
    """Everything an evaluator is given.

    Parameters
    ----------
    sae
        The autoencoder under evaluation, already in eval mode.
    step
        Current optimizer step.
    name
        Name of the trainer being evaluated, for namespacing metrics.
    hook_name
        The activation stream this autoencoder is trained on. Evaluators that
        run the backbone need it to know where to intervene.
    batches
        Activation row matrices to evaluate on.
    stats
        Running feature statistics.
    device
        Device the SAE lives on.
    trainer
        The owning trainer, for evaluators that need more context. Treat as
        read-only.
    backbone
        The backbone, when the evaluator needs to run the model (for example
        to measure downstream loss recovery). ``None`` when unavailable.
    transform
        The trainer's input transform, for evaluators that must map raw
        activations into the SAE's input space themselves.
    dead_feature_window
        Inactivity window, in steps, for dead-feature metrics.
    extras
        Free-form additional context supplied by the experiment.
    """

    sae: SAE
    step: int
    name: str = "sae"
    hook_name: str = ""
    batches: Sequence[Tensor] = ()
    stats: FeatureStatistics | None = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    trainer: Any = None
    backbone: BackboneAdapter | None = None
    transform: Any = None
    dead_feature_window: int = 10_000
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def num_rows(self) -> int:
        """Total rows across ``batches``."""
        return sum(int(b.shape[0]) for b in self.batches)


@dataclass(slots=True)
class EvaluationReport:
    """The outcome of running one evaluator.

    Parameters
    ----------
    name
        Evaluator name.
    metrics
        Scalars it produced. Empty when it failed.
    seconds
        Wall-clock duration.
    error
        Short description of the failure, or ``None`` on success.
    traceback_text
        Full traceback when the evaluator raised.
    """

    name: str
    metrics: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0
    error: str | None = None
    traceback_text: str | None = None

    @property
    def ok(self) -> bool:
        """Whether the evaluator completed without raising."""
        return self.error is None


class Evaluator(ABC):
    """Base class for evaluators.

    Parameters
    ----------
    name
        Identifier, used to namespace the metrics it returns.
    every
        Run every ``every`` optimizer steps. ``None`` runs only when explicitly
        requested (for example at the end of training).
    at_start
        Also run at step 0.
    at_end
        Also run when training finishes, regardless of the step count.
    requires_backbone
        Skip with a clear message when ``EvalContext.backbone`` is
        ``None``.
    """

    def __init__(
        self,
        name: str,
        *,
        every: int | None = None,
        at_start: bool = False,
        at_end: bool = True,
        requires_backbone: bool = False,
    ) -> None:
        if every is not None and every < 1:
            raise ConfigError(f"every must be >= 1 or None, got {every}")
        self.name = name
        self.every = every
        self.at_start = at_start
        self.at_end = at_end
        self.requires_backbone = requires_backbone

    def should_run(self, step: int, *, final: bool = False) -> bool:
        """Whether this evaluator runs at ``step``.

        Parameters
        ----------
        step
            Current optimizer step.
        final
            Whether this is the end-of-training call.

        Returns
        -------
        bool
            ``True`` when the evaluator should run.
        """
        if final:
            return self.at_end
        if step == 0:
            return self.at_start
        return self.every is not None and step % self.every == 0

    @abstractmethod
    def evaluate(self, ctx: EvalContext) -> Mapping[str, float]:
        """Compute this evaluator's metrics.

        Parameters
        ----------
        ctx
            The evaluation context.

        Returns
        -------
        Mapping of str to float
            Named scalars.
        """

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, every={self.every})"


class MetricEvaluator(Evaluator):
    """Run a list of metrics over the context's activation batches.

    Batch-level metrics are averaged over batches, weighted by row count;
    model-level metrics are computed once.

    Parameters
    ----------
    metrics
        Metrics to run. Defaults to
        :func:`~saeflow.evaluation.metrics.default_metrics`.
    name
        Evaluator name.
    every
        Run every ``every`` steps.
    at_start, at_end
        See :class:`Evaluator`.
    max_batches
        Cap on the number of batches consumed per run, bounding evaluation
        cost on a large holdout.
    """

    def __init__(
        self,
        metrics: Sequence[Metric | str | Mapping[str, Any]] | None = None,
        *,
        name: str = "metrics",
        every: int | None = 1000,
        at_start: bool = False,
        at_end: bool = True,
        max_batches: int | None = 8,
    ) -> None:
        super().__init__(name, every=every, at_start=at_start, at_end=at_end)
        self.metrics: list[Metric] = (
            default_metrics() if metrics is None else [build_metric(m) for m in metrics]
        )
        self.max_batches = max_batches

    def evaluate(self, ctx: EvalContext) -> dict[str, float]:
        """Average every metric over the context's batches."""
        batches = list(ctx.batches)
        if self.max_batches is not None:
            batches = batches[: self.max_batches]

        totals: dict[str, float] = {}
        weights: dict[str, float] = {}

        def _accumulate(values: Mapping[str, float], weight: float) -> None:
            for key, value in values.items():
                totals[key] = totals.get(key, 0.0) + value * weight
                weights[key] = weights.get(key, 0.0) + weight

        for batch in batches:
            x = batch.to(ctx.device, ctx.sae.W_dec.dtype)
            output = ctx.sae(x)
            inp = MetricInput(
                x=x,
                output=output,
                sae=ctx.sae,
                stats=ctx.stats,
                step=ctx.step,
                dead_feature_window=ctx.dead_feature_window,
            )
            for metric in self.metrics:
                _accumulate(metric.compute(inp), float(x.shape[0]))

        if not batches:
            # Model-level metrics (decoder geometry, feature statistics) do not
            # need activations, so they still run when the holdout is empty.
            inp = MetricInput(
                sae=ctx.sae,
                stats=ctx.stats,
                step=ctx.step,
                dead_feature_window=ctx.dead_feature_window,
            )
            for metric in self.metrics:
                _accumulate(metric.compute(inp), 1.0)

        return {key: totals[key] / weights[key] for key in totals}


class FunctionEvaluator(Evaluator):
    """Wrap a plain function as an evaluator.

    Parameters
    ----------
    fn
        Callable taking an :class:`EvalContext` and returning a mapping of
        scalars.
    name
        Evaluator name; defaults to the function's ``__name__``.
    every, at_start, at_end, requires_backbone
        See :class:`Evaluator`.
    """

    def __init__(
        self,
        fn: Callable[[EvalContext], Mapping[str, float]],
        *,
        name: str | None = None,
        every: int | None = None,
        at_start: bool = False,
        at_end: bool = True,
        requires_backbone: bool = False,
    ) -> None:
        super().__init__(
            name or getattr(fn, "__name__", "custom"),
            every=every,
            at_start=at_start,
            at_end=at_end,
            requires_backbone=requires_backbone,
        )
        self.fn = fn

    def evaluate(self, ctx: EvalContext) -> Mapping[str, float]:
        """Call the wrapped function."""
        return self.fn(ctx)


def evaluator(
    fn: Callable[[EvalContext], Mapping[str, float]] | None = None,
    *,
    every: int | None = None,
    name: str | None = None,
    at_start: bool = False,
    at_end: bool = True,
    requires_backbone: bool = False,
) -> Any:
    """Turn a function into an :class:`Evaluator`.

    Parameters
    ----------
    fn
        The function, when used without parentheses.
    every
        Run every ``every`` optimizer steps.
    name
        Evaluator name; defaults to the function's name.
    at_start, at_end, requires_backbone
        See :class:`Evaluator`.

    Returns
    -------
    FunctionEvaluator or callable
        The wrapped evaluator, or a decorator when ``fn`` is omitted.

    Examples
    --------
    >>> @evaluator(every=10_000)
    ... def semantic_coherence(ctx: EvalContext) -> dict[str, float]:
    ...     return {"coherence": 0.0}
    >>> semantic_coherence.name, semantic_coherence.every
    ('semantic_coherence', 10000)
    """

    def _wrap(target: Callable[[EvalContext], Mapping[str, float]]) -> FunctionEvaluator:
        return FunctionEvaluator(
            target,
            name=name,
            every=every,
            at_start=at_start,
            at_end=at_end,
            requires_backbone=requires_backbone,
        )

    return _wrap if fn is None else _wrap(fn)


class EvaluationSuite:
    """Run a group of evaluators safely.

    Parameters
    ----------
    evaluators
        The evaluators to manage.
    isolate_rng
        Save and restore RNG state around each run, so that evaluation cannot
        shift the training random stream.
    detect_mutation
        Fingerprint the training state before and after each evaluator and
        raise if it changed. Covers the SAE's parameters *and* buffers, the
        transform's running statistics, and the feature counters -- an evaluator
        that resets the statistics or renormalises the transform corrupts the run
        just as thoroughly as one that writes to a weight. On by default.

    Examples
    --------
    >>> suite = EvaluationSuite([MetricEvaluator(every=100)])
    >>> len(suite)
    1
    """

    def __init__(
        self,
        evaluators: Sequence[Evaluator] = (),
        *,
        isolate_rng: bool = True,
        detect_mutation: bool | None = None,
    ) -> None:
        self.evaluators = list(evaluators)
        self.isolate_rng = isolate_rng
        self.detect_mutation = True if detect_mutation is None else detect_mutation
        #: Names of evaluators that have run at least once, for the end-of-run
        #: report on schedules that never came due.
        self.ran: set[str] = set()

    def due(self, step: int, *, final: bool = False) -> list[Evaluator]:
        """Return the evaluators scheduled to run at ``step``."""
        return [e for e in self.evaluators if e.should_run(step, final=final)]

    @staticmethod
    def _fingerprint(ctx: EvalContext) -> tuple[float, ...]:
        """Fingerprint everything an evaluator could mutate but must not.

        A sum over the parameters is not enough on two counts. It misses any
        edit that cancels out -- a permutation of the dictionary, or two
        compensating writes -- so each tensor contributes an index-weighted term
        as well. And parameters are not the only training state: ``ctx.stats``
        feeds dead-feature detection and resampling, and ``ctx.transform`` holds
        the running normalisation applied to every subsequent row. Both are
        reachable from the context and neither is covered by a weight checksum.
        """
        with torch.no_grad():
            parts: list[float] = []
            tensors = [*ctx.sae.parameters(), *ctx.sae.buffers()]
            if ctx.transform is not None:
                tensors.extend(ctx.transform.buffers())
            if ctx.stats is not None:
                tensors.extend(ctx.stats.buffers())
            for tensor in tensors:
                flat = tensor.detach().reshape(-1)
                if not flat.numel():
                    continue
                accumulate = accumulator_dtype(flat.device)
                weights = torch.arange(1, flat.numel() + 1, device=flat.device, dtype=accumulate)
                values = flat.to(accumulate)
                parts.append(float(values.sum()))
                parts.append(float(values @ weights))
            return tuple(parts)

    def run(
        self,
        ctx: EvalContext,
        *,
        final: bool = False,
        force: bool = False,
    ) -> list[EvaluationReport]:
        """Run the due evaluators against ``ctx``.

        Parameters
        ----------
        ctx
            The evaluation context.
        final
            Whether this is the end-of-training call.
        force
            Run every evaluator regardless of its schedule.

        Returns
        -------
        list of EvaluationReport
            One report per evaluator that ran, successful or not.
        """
        selected = self.evaluators if force else self.due(ctx.step, final=final)
        if not selected:
            return []
        self.ran.update(item.name for item in selected)

        reports: list[EvaluationReport] = []
        was_training = ctx.sae.training
        rng_state = get_rng_state() if self.isolate_rng else None
        checksum_before = self._fingerprint(ctx) if self.detect_mutation else None

        ctx.sae.eval()
        # The transform is training state too: its running statistics are updated
        # in forward(), so an evaluator that pushes rows through ctx.transform
        # would otherwise shift the normalisation of every subsequent row.
        transform_was_training = ctx.transform is not None and ctx.transform.training
        if ctx.transform is not None:
            ctx.transform.eval()
        try:
            for item in selected:
                reports.append(self._run_one(item, ctx, checksum_before))
        finally:
            ctx.sae.train(was_training)
            if ctx.transform is not None:
                ctx.transform.train(transform_was_training)
            if rng_state is not None:
                set_rng_state(rng_state)
        return reports

    def _run_one(
        self,
        item: Evaluator,
        ctx: EvalContext,
        checksum_before: tuple[float, ...] | None,
    ) -> EvaluationReport:
        if item.requires_backbone and ctx.backbone is None:
            return EvaluationReport(
                name=item.name,
                error="requires a backbone, but the experiment did not provide one",
            )
        start = time.perf_counter()
        try:
            with torch.no_grad():
                metrics = dict(item.evaluate(ctx))
            report = EvaluationReport(
                name=item.name,
                metrics={k: float(v) for k, v in metrics.items()},
                seconds=time.perf_counter() - start,
            )
        except Exception as exc:
            _log.warning("evaluator %r failed at step %d: %s", item.name, ctx.step, exc)
            report = EvaluationReport(
                name=item.name,
                seconds=time.perf_counter() - start,
                error=f"{type(exc).__name__}: {exc}",
                traceback_text=traceback.format_exc(),
            )
        # Checked on the failure path too. An evaluator that writes and *then*
        # raises is the likeliest way to corrupt the model by accident, and
        # returning early on the exception would skip exactly that case.
        if checksum_before is not None and self._fingerprint(ctx) != checksum_before:
            # Reporting and continuing would checkpoint the corrupted model and
            # publish metrics from it. There is no cheap way to undo the write,
            # so the run stops here instead of quietly going on.
            raise EvaluationError(
                f"evaluator {item.name!r} changed the training state -- parameters, buffers, "
                "transform statistics, or feature counters. Evaluation must treat the context "
                "as read-only; copy anything you need to modify."
            )
        return report

    def __len__(self) -> int:
        return len(self.evaluators)

    def __repr__(self) -> str:
        return f"EvaluationSuite({[e.name for e in self.evaluators]})"


def build_evaluator(spec: Evaluator | str | Mapping[str, Any]) -> Evaluator:
    """Build an evaluator from a configuration value.

    Parameters
    ----------
    spec
        An existing evaluator, the string ``"metrics"``, or a mapping with a
        ``"name"`` key.

    Returns
    -------
    Evaluator
        The constructed evaluator.
    """
    if isinstance(spec, Evaluator):
        return spec
    if isinstance(spec, str):
        if spec == "metrics":
            return MetricEvaluator()
        raise ConfigError(f"unknown evaluator {spec!r}; expected 'metrics' or a mapping")
    kwargs = dict(spec)
    name = kwargs.pop("name", None) or kwargs.pop("type", None)
    if name != "metrics":
        raise ConfigError(
            f"unknown evaluator {name!r}; built-in evaluators from config are limited to "
            "'metrics'. Register custom evaluators in Python with @evaluator."
        )
    return MetricEvaluator(**kwargs)
