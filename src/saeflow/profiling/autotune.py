"""Throughput autotuning.

The tuner searches execution knobs -- producer batch size, queue depth,
runtime mode -- to maximise *effective trained activation vectors per second*.

It is structurally incapable of changing what the run computes. The searchable
keys are an explicit allowlist of scheduler knobs
(``AutoTuner.SAFE_KEYS``), and the activation buffer makes the SAE's row
stream independent of every one of them; asking for anything else raises rather
than silently altering training semantics.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger

__all__ = ["AutoTuner", "TrialResult", "TuneResult"]

_log = get_logger(__name__)


@dataclass(slots=True)
class TrialResult:
    """One measured candidate.

    Parameters
    ----------
    values
        The knob values tried.
    rows_per_second
        Measured throughput; ``0.0`` when the trial failed.
    seconds
        Wall-clock duration of the measurement.
    error
        Failure description, or ``None``.
    """

    values: dict[str, Any]
    rows_per_second: float = 0.0
    seconds: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        """Whether the trial completed."""
        return self.error is None


@dataclass(slots=True)
class TuneResult:
    """The outcome of a search.

    Parameters
    ----------
    best
        The winning knob values.
    baseline_rows_per_second
        Throughput of the starting configuration.
    best_rows_per_second
        Throughput of the winner.
    trials
        Every measured candidate, in evaluation order.
    """

    best: dict[str, Any]
    baseline_rows_per_second: float
    best_rows_per_second: float
    trials: list[TrialResult] = field(default_factory=list)

    @property
    def speedup(self) -> float:
        """Ratio of the winner's throughput to the baseline's."""
        if self.baseline_rows_per_second <= 0:
            return 1.0
        return self.best_rows_per_second / self.baseline_rows_per_second

    def summary(self) -> str:
        """Return a short human-readable report."""
        lines = [
            f"autotune: {len(self.trials)} trial(s), "
            f"{self.best_rows_per_second:,.0f} rows/s "
            f"({self.speedup:.2f}x baseline {self.baseline_rows_per_second:,.0f} rows/s)",
            f"  best: {self.best}",
        ]
        for trial in sorted(self.trials, key=lambda t: -t.rows_per_second):
            status = (
                f"{trial.rows_per_second:,.0f} rows/s" if trial.ok else f"FAILED ({trial.error})"
            )
            lines.append(f"  {trial.values} -> {status}")
        return "\n".join(lines)

    def as_metrics(self) -> dict[str, float]:
        """Return the headline numbers as loggable scalars."""
        return {
            "autotune/best_rows_per_second": self.best_rows_per_second,
            "autotune/baseline_rows_per_second": self.baseline_rows_per_second,
            "autotune/speedup": self.speedup,
            "autotune/trials": float(len(self.trials)),
        }


class AutoTuner:
    """Search execution knobs for maximum activation throughput.

    Parameters
    ----------
    search
        Candidate values per knob, keyed by dotted name. Every key must be in
        ``SAFE_KEYS``.
    strategy
        ``"coordinate"`` tunes one knob at a time, keeping the best value found
        so far -- ``sum(len(v))`` trials instead of ``prod(len(v))``.
        ``"grid"`` evaluates the full product.
    max_trials
        Hard cap on measurements.
    min_improvement
        Relative gain a candidate must show to displace the incumbent, which
        keeps measurement noise from picking a worse configuration.

    Raises
    ------
    ConfigError
        If ``search`` names a knob that could change training semantics.

    Examples
    --------
    >>> tuner = AutoTuner({"runtime.queue_depth": [1, 2, 4]})
    >>> result = tuner.tune(lambda values: 100.0 * values["runtime.queue_depth"])
    >>> result.best
    {'runtime.queue_depth': 4}
    """

    #: Knobs the tuner is allowed to touch. Everything here is
    #: semantics-preserving: the activation buffer re-chunks rows independently
    #: of how they were produced, transported, or copied. ``data.batch_size`` is
    #: the one with a condition attached -- see :meth:`safe_keys_for`.
    SAFE_KEYS: frozenset[str] = frozenset(
        {
            "data.batch_size",
            "runtime.queue_depth",
            "runtime.mode",
            "runtime.copy_mode",
        }
    )

    @classmethod
    def safe_keys_for(cls, transforms: Iterable[Any]) -> frozenset[str]:
        """Return the knobs that are inert given these consumer transforms.

        ``data.batch_size`` is inert only while every transform is stateless. A
        transform estimating a running normalisation applies whatever estimate it
        had when a row arrived, so regrouping the same rows into different
        producer batches changes the scaling of the early ones -- small, but not
        nothing, and not something a throughput knob should do.

        Parameters
        ----------
        transforms
            The transforms the run's consumers will apply.

        Returns
        -------
        frozenset of str
            A subset of ``SAFE_KEYS``.
        """
        if any(getattr(t, "is_stateful", False) for t in transforms):
            return cls.SAFE_KEYS - {"data.batch_size"}
        return cls.SAFE_KEYS

    def __init__(
        self,
        search: Mapping[str, Sequence[Any]],
        *,
        strategy: str = "coordinate",
        max_trials: int = 24,
        min_improvement: float = 0.02,
    ) -> None:
        if strategy not in ("coordinate", "grid"):
            raise ConfigError(f"strategy must be 'coordinate' or 'grid', got {strategy!r}")
        unsafe = set(search) - self.SAFE_KEYS
        if unsafe:
            raise ConfigError(
                f"autotune cannot search {sorted(unsafe)}: those change training semantics. "
                f"Searchable knobs are {sorted(self.SAFE_KEYS)}."
            )
        empty = [k for k, v in search.items() if not list(v)]
        if empty:
            raise ConfigError(f"autotune knob(s) {empty} have no candidate values")
        self.search = {k: list(v) for k, v in search.items()}
        self.strategy = strategy
        self.max_trials = max_trials
        self.min_improvement = min_improvement

    def _measure(
        self,
        measure: Callable[[Mapping[str, Any]], float],
        values: dict[str, Any],
        trials: list[TrialResult],
    ) -> TrialResult:
        import time

        start = time.perf_counter()
        try:
            throughput = float(measure(values))
            trial = TrialResult(
                values=dict(values),
                rows_per_second=throughput,
                seconds=time.perf_counter() - start,
            )
        except Exception as exc:
            _log.warning("autotune trial %s failed: %s", values, exc)
            trial = TrialResult(
                values=dict(values),
                seconds=time.perf_counter() - start,
                error=f"{type(exc).__name__}: {exc}",
            )
        trials.append(trial)
        _log.info(
            "autotune trial %d/%d %s -> %s",
            len(trials),
            self.max_trials,
            values,
            f"{trial.rows_per_second:,.0f} rows/s" if trial.ok else trial.error,
        )
        return trial

    def tune(
        self,
        measure: Callable[[Mapping[str, Any]], float],
        *,
        baseline: Mapping[str, Any] | None = None,
    ) -> TuneResult:
        """Search for the fastest knob setting.

        Parameters
        ----------
        measure
            Callable taking a knob mapping and returning activation rows per
            second. It must not mutate training state -- run it before
            training starts, on throwaway components.
        baseline
            Starting point. Defaults to the first candidate of each knob.

        Returns
        -------
        TuneResult
            The winner, the baseline, and every trial.
        """
        trials: list[TrialResult] = []
        current = dict(baseline) if baseline else {k: v[0] for k, v in self.search.items()}
        for key, options in self.search.items():
            current.setdefault(key, options[0])

        base_trial = self._measure(measure, dict(current), trials)
        best_values = dict(current)
        best_rate = base_trial.rows_per_second

        if self.strategy == "grid":
            for values in self._grid_candidates():
                if len(trials) >= self.max_trials:
                    _log.info("autotune stopped at the %d-trial cap", self.max_trials)
                    break
                if values == best_values:
                    continue
                trial = self._measure(measure, values, trials)
                if trial.ok and trial.rows_per_second > best_rate * (1.0 + self.min_improvement):
                    best_rate = trial.rows_per_second
                    best_values = dict(values)
        else:
            # Coordinate descent: each knob is searched against the *current*
            # incumbent, so an improvement found on one knob carries into the
            # next one instead of being evaluated against a stale baseline.
            stopped = False
            for key, options in self.search.items():
                if stopped:
                    break
                for option in options:
                    if len(trials) >= self.max_trials:
                        _log.info("autotune stopped at the %d-trial cap", self.max_trials)
                        stopped = True
                        break
                    values = {**best_values, key: option}
                    if values == best_values:
                        continue
                    trial = self._measure(measure, values, trials)
                    if trial.ok and trial.rows_per_second > best_rate * (
                        1.0 + self.min_improvement
                    ):
                        best_rate = trial.rows_per_second
                        best_values = values

        return TuneResult(
            best=best_values,
            baseline_rows_per_second=base_trial.rows_per_second,
            best_rows_per_second=best_rate,
            trials=trials,
        )

    def _grid_candidates(self) -> list[dict[str, Any]]:
        """Every combination of knob values."""
        keys = list(self.search)
        return [
            dict(zip(keys, combo, strict=True))
            for combo in itertools.product(*(self.search[k] for k in keys))
        ]

    def __repr__(self) -> str:
        return f"AutoTuner(search={self.search}, strategy={self.strategy!r})"
