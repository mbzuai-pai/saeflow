"""Activation production and transport.

The runtime owns *when* activations are produced and *how* they reach
consumers -- threading, queueing, backpressure, buffer lifetime. It owns no
optimization state: what a consumer does with a batch is entirely the
consumer's business.

Two implementations are provided. :class:`SyncActivationRuntime` produces and
routes on the calling thread, which is simplest to reason about and to debug.
:class:`AsyncActivationRuntime` runs the backbone on a producer thread so the
next forward pass overlaps with SAE optimisation; because both hand the router
the identical batch sequence, switching between them cannot change training
results.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from saeflow._internal.device import resolve_optional_device
from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger
from saeflow.activation.batch import ActivationBatch
from saeflow.activation.consumer import StreamInfo
from saeflow.activation.queue import ActivationQueue, _Sentinel
from saeflow.activation.router import ActivationRouter
from saeflow.data.sources import DataSource

if TYPE_CHECKING:  # pragma: no cover
    from saeflow.backbone.base import BackboneAdapter

__all__ = [
    "ActivationProducer",
    "ActivationRuntime",
    "AsyncActivationRuntime",
    "RuntimeStats",
    "StepResult",
    "SyncActivationRuntime",
    "build_runtime",
]

_log = get_logger(__name__)


@dataclass
class RuntimeStats:
    """Cumulative counters for one runtime.

    Parameters
    ----------
    steps
        Producer steps completed (one backbone forward each).
    rows
        Activation vectors produced, summed over hooks.
    deliveries
        ``(consumer, batch)`` pairs delivered by the router.
    produce_seconds
        Wall-clock time inside the backbone.
    route_seconds
        Wall-clock time inside the router, which includes consumer work in the
        synchronous runtime.
    queue
        Queue counters, empty for the synchronous runtime.
    """

    steps: int = 0
    rows: int = 0
    deliveries: int = 0
    produce_seconds: float = 0.0
    route_seconds: float = 0.0
    queue: dict[str, float] = field(default_factory=dict)

    @property
    def rows_per_second(self) -> float:
        """Activation vectors produced per wall-clock second."""
        elapsed = self.produce_seconds + self.route_seconds
        return self.rows / elapsed if elapsed > 0 else 0.0

    def as_dict(self) -> dict[str, float]:
        """Return the counters as a flat dict for logging."""
        out = {
            "runtime/steps": float(self.steps),
            "runtime/rows": float(self.rows),
            "runtime/deliveries": float(self.deliveries),
            "runtime/produce_seconds": self.produce_seconds,
            "runtime/route_seconds": self.route_seconds,
            "runtime/rows_per_second": self.rows_per_second,
        }
        out.update({f"runtime/queue/{k}": v for k, v in self.queue.items()})
        return out


@dataclass(frozen=True, slots=True)
class StepResult:
    """Outcome of routing one producer step.

    Parameters
    ----------
    step
        Zero-based index of the producer step.
    uid
        Sequence number shared by every hook's batch in this step.
    rows
        Activation vectors produced in this step.
    deliveries
        ``(consumer, batch)`` pairs delivered.
    produce_seconds
        Time spent in the backbone for this step.
    route_seconds
        Time spent routing this step.
    """

    step: int
    uid: int
    rows: int
    deliveries: int
    produce_seconds: float
    route_seconds: float


class ActivationProducer:
    """Turn input batches into uid-tagged activation batches.

    Parameters
    ----------
    backbone
        The adapter that runs the model and captures hooks.
    source
        The data source feeding the backbone.
    device
        Device the activations are moved to before routing. ``None`` keeps them
        where the backbone produced them.
    max_steps
        Stop after this many forward passes; ``None`` runs until the source is
        exhausted.

    Notes
    -----
    The producer assigns one uid per *step*, shared by every hook captured in
    that step. Uids are monotonic across a resume, which is what lets the
    delivery ledger prove exactness over a multi-day run.
    """

    def __init__(
        self,
        backbone: BackboneAdapter,
        source: DataSource,
        *,
        device: torch.device | str | None = None,
        max_steps: int | None = None,
    ) -> None:
        self.backbone = backbone
        self.source = source
        self.device = resolve_optional_device(device)
        self.max_steps = max_steps
        self._next_uid = 0
        self._steps = 0

    @property
    def next_uid(self) -> int:
        """Uid that will be assigned to the next produced step."""
        return self._next_uid

    @property
    def steps(self) -> int:
        """Number of forward passes performed."""
        return self._steps

    def __iter__(self) -> Iterator[tuple[int, dict[str, ActivationBatch]]]:
        """Yield ``(uid, batches)`` pairs until the source or budget runs out."""
        iterator = iter(self.source)
        while True:
            # Check the budget *before* pulling: a batch drawn and then
            # discarded is a batch the next resumed run never sees.
            if self.max_steps is not None and self._steps >= self.max_steps:
                return
            try:
                inputs = next(iterator)
            except StopIteration:
                return
            batches = dict(self.backbone.forward(inputs))
            uid = self._next_uid
            tagged = {
                name: (
                    batch.replace(uid=uid).to(self.device)
                    if self.device
                    else batch.replace(uid=uid)
                )
                for name, batch in batches.items()
            }
            self._next_uid += 1
            self._steps += 1
            yield uid, tagged

    def __repr__(self) -> str:
        budget = "unbounded" if self.max_steps is None else str(self.max_steps)
        return (
            f"ActivationProducer(hooks={list(self.backbone.hook_names)}, "
            f"steps={self._steps}/{budget}, next_uid={self._next_uid})"
        )

    def state_dict(self) -> dict[str, Any]:
        """Snapshot the uid counter and the data source position."""
        return {
            "next_uid": self._next_uid,
            "steps": self._steps,
            "source": self.source.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a snapshot produced by :meth:`state_dict`."""
        self._next_uid = int(state.get("next_uid", 0))
        self._steps = int(state.get("steps", 0))
        if "source" in state:
            self.source.load_state_dict(state["source"])


class ActivationRuntime(ABC):
    """Base class for activation transport strategies.

    Parameters
    ----------
    producer
        Source of uid-tagged activation batches.
    router
        Fan-out to consumers.
    rank, world_size
        Distributed coordinates, forwarded to consumers via
        :class:`~saeflow.activation.consumer.StreamInfo`.
    d_model
        Activation width per hook. Only needed when the producer cannot be
        asked -- a sharded consumer rank has no backbone to interrogate, so
        the width has to be supplied rather than discovered.
    """

    def __init__(
        self,
        producer: ActivationProducer,
        router: ActivationRouter,
        *,
        rank: int = 0,
        world_size: int = 1,
        d_model: Mapping[str, int] | None = None,
    ) -> None:
        self.producer = producer
        self.router = router
        self.rank = rank
        self.world_size = world_size
        self.d_model_override = dict(d_model) if d_model else None
        self.stats = RuntimeStats()
        self._started = False

    # -- lifecycle ---------------------------------------------------------

    def _stream_info(self) -> StreamInfo:
        backbone = getattr(self.producer, "backbone", None)
        device = getattr(self.producer, "device", None) or getattr(backbone, "device", None)
        widths = self.d_model_override
        if widths is None:
            getter = getattr(backbone, "d_models", None)
            widths = getter() if callable(getter) else {}
            if not isinstance(widths, Mapping):  # pragma: no cover - defensive
                widths = {}
        return StreamInfo(
            hook_names=tuple(self.router.hook_names),
            d_model=widths,
            device=torch.device(device) if device is not None else torch.device("cpu"),
            rank=self.rank,
            world_size=self.world_size,
        )

    def start(self) -> None:
        """Announce the stream to every consumer. Idempotent."""
        if self._started:
            return
        self.router.start(self._stream_info())
        self._started = True

    def finish(self) -> None:
        """Close the stream and verify delivery exactness. Idempotent."""
        if not self._started:
            return
        self.router.finish()
        self._started = False
        self.router.ledger.verify()

    # -- streaming ---------------------------------------------------------

    @abstractmethod
    def stream(self) -> Iterator[StepResult]:
        """Yield one :class:`StepResult` per routed producer step."""

    def run(self, max_steps: int | None = None) -> RuntimeStats:
        """Drain the stream to completion.

        Parameters
        ----------
        max_steps
            Optional cap on the number of steps consumed here, on top of the
            producer's own ``max_steps``.

        Returns
        -------
        RuntimeStats
            Cumulative counters for the run.
        """
        for i, _ in enumerate(self.stream(), start=1):
            if max_steps is not None and i >= max_steps:
                break
        return self.stats

    def _record(self, result: StepResult) -> None:
        self.stats.steps += 1
        self.stats.rows += result.rows
        self.stats.deliveries += result.deliveries
        self.stats.produce_seconds += result.produce_seconds
        self.stats.route_seconds += result.route_seconds

    @staticmethod
    def _rows(batches: Mapping[str, ActivationBatch]) -> int:
        return sum(b.num_rows for b in batches.values())

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(consumers={len(self.router.consumers)}, "
            f"steps={self.stats.steps}, rows={self.stats.rows})"
        )


class SyncActivationRuntime(ActivationRuntime):
    """Produce and route on the calling thread.

    The simplest correct runtime: no threads, no queue, deterministic
    interleaving. Use it for debugging, for CPU tests, and whenever the
    backbone is cheap relative to the SAEs.

    Parameters
    ----------
    producer, router, rank, world_size, d_model
        See :class:`ActivationRuntime`. This runtime adds none of its own:
        having no queue is the whole point, so there is nothing to tune.
    """

    def stream(self) -> Iterator[StepResult]:
        """Yield one :class:`StepResult` per routed producer step."""
        self.start()
        try:
            step = 0
            producer = iter(self.producer)
            while True:
                t0 = time.perf_counter()
                try:
                    uid, batches = next(producer)
                except StopIteration:
                    return
                t1 = time.perf_counter()
                deliveries = self.router.route(batches)
                t2 = time.perf_counter()
                result = StepResult(
                    step=step,
                    uid=uid,
                    rows=self._rows(batches),
                    deliveries=deliveries,
                    produce_seconds=t1 - t0,
                    route_seconds=t2 - t1,
                )
                self._record(result)
                step += 1
                yield result
        finally:
            self.finish()


class AsyncActivationRuntime(ActivationRuntime):
    """Run the backbone on a producer thread, ahead of the consumers.

    The producer fills a bounded queue while the calling thread routes and
    trains. When consumers fall behind, the queue fills and the producer blocks
    -- activations are never dropped, throughput simply settles at the slower
    of the two stages.

    Parameters
    ----------
    producer, router, rank, world_size, d_model
        See :class:`ActivationRuntime`.
    queue_depth
        Number of producer steps that may be buffered ahead. Larger values
        smooth over jitter at the cost of activation memory.
    timeout
        Seconds before a blocked queue operation raises
        :class:`~saeflow._internal.errors.BackpressureTimeout`. ``None``
        waits forever.
    shutdown_timeout
        Seconds to spend unblocking and joining the producer thread when the
        stream ends early.
    """

    def __init__(
        self,
        producer: ActivationProducer,
        router: ActivationRouter,
        *,
        rank: int = 0,
        world_size: int = 1,
        queue_depth: int = 2,
        timeout: float | None = None,
        d_model: Mapping[str, int] | None = None,
        shutdown_timeout: float = 30.0,
    ) -> None:
        super().__init__(producer, router, rank=rank, world_size=world_size, d_model=d_model)
        self.shutdown_timeout = shutdown_timeout
        if queue_depth < 1:
            raise ConfigError(f"queue_depth must be >= 1, got {queue_depth}")
        self.queue: ActivationQueue[tuple[int, dict[str, ActivationBatch], float]] = (
            ActivationQueue(maxsize=queue_depth, timeout=timeout)
        )
        self._error: BaseException | None = None
        self._stop = threading.Event()

    def _produce(self) -> None:
        try:
            producer = iter(self.producer)
            # The budget check comes *before* the pull. Pulling and then noticing
            # the stop flag would advance the data source and the uid counter past
            # a batch nobody ever routed, which shows up on the next resume as a
            # gap between the producer position and the delivery ledger.
            while not self._stop.is_set():
                try:
                    uid, batches = next(producer)
                except StopIteration:
                    break
                self.queue.put((uid, batches, time.perf_counter()))
        except BaseException as exc:
            self._error = exc
        finally:
            self.queue.close()

    def __repr__(self) -> str:
        return (
            f"AsyncActivationRuntime(consumers={len(self.router.consumers)}, "
            f"steps={self.stats.steps}, rows={self.stats.rows}, queue={self.queue!r})"
        )

    def _route_pending(self, step: int) -> int:
        """Route everything still queued and return the next step index.

        The producer runs ahead of the consumer, so when the consumer stops
        early -- a step budget, a preemption signal, an exception downstream --
        the queue still holds batches that have already been taken out of the
        data source and stamped with a uid. Discarding them loses activations
        outright: the next resume finds the producer position ahead of the
        delivery ledger and refuses to start. Routing them instead keeps the two
        in agreement, at the cost of overshooting a step cap by up to
        ``queue_depth`` steps. Their results are recorded in :attr:`stats` but
        not yielded, because the generator is already closing.
        """
        for item in self.queue.drain():
            if isinstance(item, _Sentinel):
                continue
            uid, batches, _ready_at = item
            started = time.perf_counter()
            deliveries = self.router.route(batches)
            self._record(
                StepResult(
                    step=step,
                    uid=uid,
                    rows=self._rows(batches),
                    deliveries=deliveries,
                    produce_seconds=0.0,
                    route_seconds=time.perf_counter() - started,
                )
            )
            step += 1
        return step

    def stream(self) -> Iterator[StepResult]:
        """Yield one :class:`StepResult` per routed producer step."""
        self.start()
        self._stop.clear()
        self._error = None
        thread = threading.Thread(target=self._produce, name="saeflow-producer", daemon=True)
        # Timings are measured on the producer thread and carried on the queue,
        # so produce/route stay separable even though they overlap in time.
        last_ready = time.perf_counter()
        thread.start()
        step = 0
        try:
            while True:
                item = self.queue.get()
                if isinstance(item, _Sentinel):
                    break
                uid, batches, ready_at = item
                t1 = time.perf_counter()
                deliveries = self.router.route(batches)
                t2 = time.perf_counter()
                result = StepResult(
                    step=step,
                    uid=uid,
                    rows=self._rows(batches),
                    deliveries=deliveries,
                    produce_seconds=max(0.0, ready_at - last_ready),
                    route_seconds=t2 - t1,
                )
                last_ready = max(ready_at, t1)
                self._record(result)
                step += 1
                yield result
            if self._error is not None:
                raise self._error
        finally:
            self._stop.set()
            # The stop flag is only observed between items, and a producer that
            # is blocked in put() on a full queue never gets there. Emptying the
            # queue while joining unblocks it, which is what makes an early break
            # -- a step budget, a preemption signal -- return promptly instead of
            # waiting out the join timeout.
            deadline = time.perf_counter() + self.shutdown_timeout
            while thread.is_alive() and time.perf_counter() < deadline:
                step = self._route_pending(step)
                thread.join(timeout=0.02)
            if thread.is_alive():  # pragma: no cover - only on a wedged backbone
                _log.error(
                    "producer thread did not stop within %.0fs; the backbone forward is "
                    "likely blocked",
                    self.shutdown_timeout,
                )
            self._route_pending(step)
            self.stats.queue = dict(self.queue.metrics())
            self.finish()


def build_runtime(
    producer: ActivationProducer,
    router: ActivationRouter,
    *,
    mode: str = "sync",
    rank: int = 0,
    world_size: int = 1,
    queue_depth: int = 2,
    timeout: float | None = None,
    d_model: Mapping[str, int] | None = None,
) -> ActivationRuntime:
    """Construct a runtime by name.

    Parameters
    ----------
    producer, router, rank, world_size, queue_depth, timeout, d_model
        Forwarded to the runtime.
    mode
        ``"sync"`` or ``"async"``.

    Returns
    -------
    ActivationRuntime
        The constructed runtime.
    """
    if mode == "sync":
        return SyncActivationRuntime(
            producer, router, rank=rank, world_size=world_size, d_model=d_model
        )
    if mode == "async":
        return AsyncActivationRuntime(
            producer,
            router,
            rank=rank,
            world_size=world_size,
            queue_depth=queue_depth,
            timeout=timeout,
            d_model=d_model,
        )
    raise ConfigError(f"unknown runtime mode {mode!r}; expected 'sync' or 'async'")
