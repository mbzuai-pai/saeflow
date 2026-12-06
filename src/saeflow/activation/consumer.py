"""The consumer contract.

The router knows nothing about sparse autoencoders. It knows about
:class:`ActivationConsumer` -- anything that can be handed an
:class:`~saeflow.activation.batch.ActivationBatch`. Trainers, probes,
transcoders and recorders all plug in through this one interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch

from saeflow.activation.batch import ActivationBatch

__all__ = [
    "ActivationConsumer",
    "ActivationRecorder",
    "BaseActivationConsumer",
    "CollectingConsumer",
    "StreamInfo",
]


@dataclass(frozen=True, slots=True)
class StreamInfo:
    """Static description of the activation stream a consumer is attached to.

    Passed to :meth:`ActivationConsumer.on_stream_start` so consumers can size
    buffers and validate their configuration before the first batch arrives.

    Parameters
    ----------
    hook_names
        Every hook the runtime produces (not only the consumer's own).
    d_model
        Width of each hook's activations, keyed by hook name.
    device
        Device the activations will be delivered on.
    rank
        Distributed rank of the process hosting this consumer.
    world_size
        Total number of processes.
    metadata
        Free-form extra information from the runtime.
    """

    hook_names: tuple[str, ...]
    d_model: Mapping[str, int]
    device: torch.device
    rank: int = 0
    world_size: int = 1
    metadata: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class ActivationConsumer(Protocol):
    """Structural type for anything the router can deliver activations to.

    Notes
    -----
    Implementations must not mutate the incoming batch: its tensor is shared
    with every other consumer subscribed to the same hook.
    """

    @property
    def name(self) -> str:
        """Unique, stable identifier used in logs, metrics, and checkpoints."""
        ...

    @property
    def hook_names(self) -> Sequence[str]:
        """Hook names this consumer subscribes to."""
        ...

    def consume(self, batch: ActivationBatch) -> None:
        """Handle one activation batch.

        Parameters
        ----------
        batch
            The batch. Read-only.
        """
        ...

    def on_stream_start(self, info: StreamInfo) -> None:
        """Prepare for the first batch."""
        ...

    def on_stream_end(self) -> None:
        """Release resources after the last batch, including on early termination."""
        ...


class BaseActivationConsumer(ABC):
    """Convenience base class implementing the optional lifecycle hooks.

    Parameters
    ----------
    name
        Unique identifier for this consumer.
    hook_names
        The hooks to subscribe to.
    """

    def __init__(self, name: str, hook_names: Sequence[str]) -> None:
        if not name:
            raise ValueError("consumer name must be a non-empty string")
        if not hook_names:
            raise ValueError(f"consumer {name!r} must subscribe to at least one hook")
        self._name = name
        self._hook_names = tuple(hook_names)

    @property
    def name(self) -> str:
        """Unique, stable identifier used in logs, metrics, and checkpoints."""
        return self._name

    @property
    def hook_names(self) -> tuple[str, ...]:
        """Hook names this consumer subscribes to."""
        return self._hook_names

    @abstractmethod
    def consume(self, batch: ActivationBatch) -> None:
        """Handle one activation batch."""

    def on_stream_start(self, info: StreamInfo) -> None:  # noqa: B027 - optional hook
        """Prepare for the first batch. Default: no-op."""

    def on_stream_end(self) -> None:  # noqa: B027 - optional hook
        """Release resources after the last batch. Default: no-op."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self._name!r}, hooks={list(self._hook_names)})"


class CollectingConsumer(BaseActivationConsumer):
    """Accumulate every batch in memory.

    Intended for tests, notebooks, and small-scale analysis; it holds every
    activation it is given, so it is not suitable for long runs.

    Parameters
    ----------
    name
        Unique identifier.
    hook_names
        Hooks to subscribe to.
    store_values
        Keep the activation tensors (``True``) or only the uids (``False``).
    """

    def __init__(
        self,
        name: str,
        hook_names: Sequence[str],
        *,
        store_values: bool = True,
    ) -> None:
        super().__init__(name, hook_names)
        self.store_values = store_values
        self.batches: list[ActivationBatch] = []
        self.uids: list[tuple[str, int]] = []
        self.started = False
        self.finished = False

    def on_stream_start(self, info: StreamInfo) -> None:
        """Record that the stream started."""
        self.started = True

    def consume(self, batch: ActivationBatch) -> None:
        """Store the batch (or just its uid)."""
        self.uids.append((batch.hook_name, batch.uid))
        if self.store_values:
            self.batches.append(batch)

    def on_stream_end(self) -> None:
        """Record that the stream ended."""
        self.finished = True

    @property
    def num_rows(self) -> int:
        """Total number of activation vectors seen."""
        return sum(b.num_rows for b in self.batches)


class ActivationRecorder(BaseActivationConsumer):
    """Write incoming activations to disk in fixed-size shards.

    SAEFlow trains on the fly by default; this consumer exists for the cases
    where a cached activation dataset is genuinely wanted (ablation studies,
    sharing activations between teams, debugging a backbone).

    Parameters
    ----------
    name
        Unique identifier.
    hook_names
        Hooks to subscribe to.
    output_dir
        Directory shards are written to; created if missing.
    rows_per_shard
        Number of activation vectors per shard file.
    dtype
        Storage dtype. ``torch.float16`` halves disk usage at negligible cost
        for most interpretability work.
    """

    def __init__(
        self,
        name: str,
        hook_names: Sequence[str],
        output_dir: str | Path,
        *,
        rows_per_shard: int = 1_000_000,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__(name, hook_names)
        self.output_dir = Path(output_dir)
        self.rows_per_shard = rows_per_shard
        self.dtype = dtype
        self._buffers: dict[str, list[torch.Tensor]] = {}
        self._counts: dict[str, int] = {}
        self._shard_index: dict[str, int] = {}

    def on_stream_start(self, info: StreamInfo) -> None:
        """Create the output directory."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def consume(self, batch: ActivationBatch) -> None:
        """Buffer the batch and flush a shard when it is full."""
        rows = batch.valid_rows().values.detach().to(self.dtype).cpu()
        hook = batch.hook_name
        self._buffers.setdefault(hook, []).append(rows)
        self._counts[hook] = self._counts.get(hook, 0) + rows.shape[0]
        if self._counts[hook] >= self.rows_per_shard:
            self._flush(hook)

    def on_stream_end(self) -> None:
        """Flush any partially filled shards."""
        for hook in list(self._buffers):
            self._flush(hook)

    def _flush(self, hook: str) -> None:
        chunks = self._buffers.get(hook)
        if not chunks:
            return
        index = self._shard_index.get(hook, 0)
        path = self.output_dir / f"{hook}-{index:05d}.pt"
        torch.save({"hook_name": hook, "values": torch.cat(chunks, dim=0)}, path)
        self._shard_index[hook] = index + 1
        self._buffers[hook] = []
        self._counts[hook] = 0
