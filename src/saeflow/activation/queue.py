"""A bounded activation queue with real backpressure.

SAEFlow never drops activations. When consumers fall behind, the producer
blocks: throughput degrades but the training stream stays exact. The queue
records how long it spent blocked so the profiler can attribute the stall to
the producer or the consumers.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Generic, TypeVar

from saeflow._internal.errors import BackpressureTimeout

__all__ = ["ActivationQueue", "QueueStats"]

T = TypeVar("T")


class _Sentinel:
    """End-of-stream marker."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<end-of-stream>"


SENTINEL: Final = _Sentinel()


@dataclass
class QueueStats:
    """Counters describing queue behaviour over a run.

    Parameters
    ----------
    put_count
        Items enqueued.
    get_count
        Items dequeued.
    put_block_seconds
        Total time producers spent blocked on a full queue.
    get_block_seconds
        Total time consumers spent blocked on an empty queue.
    high_water_mark
        Largest observed queue depth.
    """

    put_count: int = 0
    get_count: int = 0
    put_block_seconds: float = 0.0
    get_block_seconds: float = 0.0
    high_water_mark: int = 0

    def as_dict(self) -> dict[str, float]:
        """Return the counters as a flat dict of floats."""
        return {
            "put_count": float(self.put_count),
            "get_count": float(self.get_count),
            "put_block_seconds": self.put_block_seconds,
            "get_block_seconds": self.get_block_seconds,
            "high_water_mark": float(self.high_water_mark),
        }


class ActivationQueue(Generic[T]):
    """A bounded, thread-safe FIFO queue that blocks instead of dropping.

    Parameters
    ----------
    maxsize
        Maximum number of queued items. Must be at least 1; this is the knob
        that trades peak memory against producer/consumer overlap.
    timeout
        Seconds to wait before raising
        :class:`~saeflow._internal.errors.BackpressureTimeout`. ``None`` waits
        forever, which is the right default for training but makes deadlocks
        silent -- tests set a finite timeout.

    Examples
    --------
    >>> q: ActivationQueue[int] = ActivationQueue(maxsize=2)
    >>> q.put(1)
    >>> q.get()
    1
    """

    def __init__(self, maxsize: int = 4, *, timeout: float | None = None) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
        self._maxsize = maxsize
        self._timeout = timeout
        self._stats = QueueStats()
        self._lock = threading.Lock()

    @property
    def maxsize(self) -> int:
        """Configured capacity."""
        return self._maxsize

    @property
    def stats(self) -> QueueStats:
        """Live queue counters."""
        return self._stats

    def qsize(self) -> int:
        """Approximate current depth."""
        return self._queue.qsize()

    def put(self, item: T) -> None:
        """Enqueue an item, blocking while the queue is full.

        Parameters
        ----------
        item
            The item to enqueue.

        Raises
        ------
        BackpressureTimeout
            If the queue stayed full for longer than the configured timeout.
        """
        self._put_raw(item)

    def close(self) -> None:
        """Enqueue the end-of-stream sentinel."""
        self._put_raw(SENTINEL)

    def _put_raw(self, item: Any) -> None:
        start = time.perf_counter()
        try:
            self._queue.put(item, block=True, timeout=self._timeout)
        except queue.Full as exc:
            raise BackpressureTimeout(
                f"activation queue (maxsize={self._maxsize}) stayed full for "
                f"{self._timeout}s; consumers are not draining"
            ) from exc
        blocked = time.perf_counter() - start
        with self._lock:
            self._stats.put_count += 1
            self._stats.put_block_seconds += blocked
            self._stats.high_water_mark = max(self._stats.high_water_mark, self._queue.qsize())

    def get(self) -> T | _Sentinel:
        """Dequeue an item, blocking while the queue is empty.

        Returns
        -------
        object
            The next item, or ``SENTINEL`` when the stream has ended.

        Raises
        ------
        BackpressureTimeout
            If the queue stayed empty for longer than the configured timeout.
        """
        start = time.perf_counter()
        try:
            item = self._queue.get(block=True, timeout=self._timeout)
        except queue.Empty as exc:
            raise BackpressureTimeout(
                f"activation queue stayed empty for {self._timeout}s; the producer stalled"
            ) from exc
        blocked = time.perf_counter() - start
        with self._lock:
            self._stats.get_count += 1
            self._stats.get_block_seconds += blocked
        return item

    def drain(self) -> list[T]:
        """Remove and return every queued item.

        Returns the items rather than discarding them: they are activations the
        producer has already pulled out of the data source, so the caller has to
        decide what happens to them. Dropping them on the floor loses data.
        """
        taken: list[T] = []
        while True:
            try:
                taken.append(self._queue.get_nowait())
            except queue.Empty:
                return taken

    def metrics(self) -> Mapping[str, float]:
        """Return the queue counters plus the current depth."""
        data = self._stats.as_dict()
        data["depth"] = float(self.qsize())
        data["capacity"] = float(self._maxsize)
        return data

    def __repr__(self) -> str:
        return f"ActivationQueue(maxsize={self._maxsize}, depth={self.qsize()})"
