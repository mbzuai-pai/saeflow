"""Timing and memory instrumentation.

The profiler answers one question: where does the wall clock go? Backbone
forward, SAE optimisation, cross-rank communication, and queue waiting are
timed separately, because the right fix differs completely depending on which
dominates -- and because guessing wrong is how tuning sessions get wasted.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from saeflow._internal.device import resolve_optional_device

__all__ = ["Profiler", "SpanStats"]


@dataclass
class SpanStats:
    """Accumulated timings for one named span.

    Parameters
    ----------
    count
        Number of times the span was entered.
    total_seconds
        Total time inside the span.
    max_seconds
        Longest single occurrence.
    """

    count: int = 0
    total_seconds: float = 0.0
    max_seconds: float = 0.0

    @property
    def mean_seconds(self) -> float:
        """Mean duration per occurrence."""
        return self.total_seconds / self.count if self.count else 0.0

    def record(self, seconds: float) -> None:
        """Fold one observation into the accumulator."""
        self.count += 1
        self.total_seconds += seconds
        self.max_seconds = max(self.max_seconds, seconds)


class Profiler:
    """Collect span timings, counters, and accelerator memory statistics.

    Parameters
    ----------
    enabled
        When ``False`` every method becomes a cheap no-op, so instrumentation
        can stay in the hot path unconditionally.
    device
        Device whose memory is sampled. ``None`` disables memory sampling.
    sync_cuda
        Synchronise CUDA before reading the clock. Required for accurate
        attribution -- without it, launch time is measured instead of kernel
        time -- but it serialises the pipeline, so it is off by default and
        enabled only while tuning.

    Examples
    --------
    >>> profiler = Profiler()
    >>> with profiler.span("backbone"):
    ...     pass
    >>> profiler.report()["profile/backbone/count"]
    1.0
    """

    #: Spans whose share of the total is reported as a utilisation fraction.
    UTILISATION_SPANS = ("backbone", "sae", "communication", "queue_wait")

    def __init__(
        self,
        *,
        enabled: bool = True,
        device: torch.device | str | None = None,
        sync_cuda: bool = False,
    ) -> None:
        self.enabled = enabled
        self.device = resolve_optional_device(device)
        self.sync_cuda = sync_cuda
        self.spans: dict[str, SpanStats] = {}
        self.counters: dict[str, float] = {}
        self._start = time.perf_counter()

    def _sync(self) -> None:
        if self.sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        """Time a block of code.

        Parameters
        ----------
        name
            Span name; reuse the same name to accumulate.

        Yields
        ------
        None
        """
        if not self.enabled:
            yield
            return
        self._sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.record(name, time.perf_counter() - start)

    def record(self, name: str, seconds: float) -> None:
        """Record a span duration measured elsewhere.

        Parameters
        ----------
        name
            Span name.
        seconds
            Duration to add.
        """
        if not self.enabled:
            return
        self.spans.setdefault(name, SpanStats()).record(seconds)

    def count(self, name: str, value: float = 1.0) -> None:
        """Add to a named counter.

        Parameters
        ----------
        name
            Counter name.
        value
            Amount to add.
        """
        if not self.enabled:
            return
        self.counters[name] = self.counters.get(name, 0.0) + value

    def memory(self) -> dict[str, float]:
        """Return current and peak accelerator memory in MiB.

        Returns
        -------
        dict of str to float
            Empty when no CUDA device is configured.
        """
        if self.device is None or self.device.type != "cuda" or not torch.cuda.is_available():
            return {}
        return {
            "memory/allocated_mib": torch.cuda.memory_allocated(self.device) / 2**20,
            "memory/reserved_mib": torch.cuda.memory_reserved(self.device) / 2**20,
            "memory/max_allocated_mib": torch.cuda.max_memory_allocated(self.device) / 2**20,
        }

    @property
    def elapsed_seconds(self) -> float:
        """Wall-clock seconds since construction or the last :meth:`reset`."""
        return time.perf_counter() - self._start

    def report(self) -> dict[str, float]:
        """Return every measurement as a flat dict of floats.

        Returns
        -------
        dict of str to float
            Span totals and means, counters, utilisation fractions, and memory.
        """
        out: dict[str, float] = {"profile/elapsed_seconds": self.elapsed_seconds}
        for name, stats in sorted(self.spans.items()):
            out[f"profile/{name}/count"] = float(stats.count)
            out[f"profile/{name}/total_seconds"] = stats.total_seconds
            out[f"profile/{name}/mean_seconds"] = stats.mean_seconds
            out[f"profile/{name}/max_seconds"] = stats.max_seconds
        elapsed = max(self.elapsed_seconds, 1e-9)
        for name in self.UTILISATION_SPANS:
            if name in self.spans:
                out[f"profile/{name}/utilization"] = self.spans[name].total_seconds / elapsed
        for name, value in sorted(self.counters.items()):
            out[f"profile/{name}"] = value
        if (rows := self.counters.get("rows")) is not None:
            out["profile/rows_per_second"] = rows / elapsed
        out.update({f"profile/{k}": v for k, v in self.memory().items()})
        return out

    def summary(self) -> str:
        """Return a short human-readable breakdown."""
        elapsed = max(self.elapsed_seconds, 1e-9)
        lines = [f"profiler: {elapsed:.2f}s total"]
        for name, stats in sorted(self.spans.items(), key=lambda kv: -kv[1].total_seconds):
            share = 100.0 * stats.total_seconds / elapsed
            lines.append(
                f"  {name:16s} {stats.total_seconds:8.3f}s ({share:5.1f}%)  "
                f"n={stats.count:<7d} mean={stats.mean_seconds * 1e3:.2f}ms"
            )
        if rows := self.counters.get("rows"):
            lines.append(f"  throughput       {rows / elapsed:,.0f} activation rows/s")
        return "\n".join(lines)

    def reset(self) -> None:
        """Clear every measurement."""
        self.spans.clear()
        self.counters.clear()
        self._start = time.perf_counter()

    def __repr__(self) -> str:
        return f"Profiler(enabled={self.enabled}, spans={sorted(self.spans)})"
