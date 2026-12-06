"""Resumable data sources feeding the backbone.

A source yields whatever the backbone's :meth:`forward` accepts -- a tensor, a
mapping of tokenizer outputs, a tuple. What SAEFlow requires is that the order
be deterministic given a seed and that the position be recoverable, so that a
resumed run continues the same stream instead of restarting it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, Protocol, runtime_checkable

import torch
from torch import Tensor

from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger

__all__ = [
    "DataSource",
    "IterableDataSource",
    "ShardedDataSource",
    "TensorDataSource",
]

_log = get_logger(__name__)


@runtime_checkable
class DataSource(Protocol):
    """Structural type for a resumable, deterministic batch source."""

    def __iter__(self) -> Iterator[Any]:
        """Yield batches from the current position."""
        ...

    def state_dict(self) -> dict[str, Any]:
        """Return a snapshot of the read position."""
        ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a snapshot produced by :meth:`state_dict`."""
        ...


class BaseDataSource(ABC):
    """Common bookkeeping for the built-in sources.

    Parameters
    ----------
    batch_size
        Number of samples per yielded batch.
    """

    def __init__(self, batch_size: int) -> None:
        if batch_size < 1:
            raise ConfigError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = batch_size
        self._position = 0
        self._epoch = 0

    @property
    def position(self) -> int:
        """Number of samples consumed so far in the current epoch."""
        return self._position

    @property
    def epoch(self) -> int:
        """Number of completed passes over the underlying data."""
        return self._epoch

    @abstractmethod
    def __iter__(self) -> Iterator[Any]:
        """Yield batches from the current position."""

    def state_dict(self) -> dict[str, Any]:
        """Return a snapshot of the read position."""
        return {"position": self._position, "epoch": self._epoch, "batch_size": self.batch_size}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a snapshot produced by :meth:`state_dict`."""
        saved_bs = int(state.get("batch_size", self.batch_size))
        if saved_bs != self.batch_size:
            _log.warning(
                "resuming a stream saved with batch_size=%d into a source with batch_size=%d; "
                "the sample order is preserved but batch boundaries shift",
                saved_bs,
                self.batch_size,
            )
        self._position = int(state.get("position", 0))
        self._epoch = int(state.get("epoch", 0))


class TensorDataSource(BaseDataSource):
    """Serve batches from in-memory tensors with a deterministic shuffle.

    Parameters
    ----------
    data
        A tensor whose first dimension indexes samples, or a mapping of such
        tensors (for example ``{"input_ids": ..., "attention_mask": ...}``).
    batch_size
        Samples per batch.
    shuffle
        Shuffle sample order within each epoch.
    seed
        Base seed; epoch ``e`` uses ``seed + e`` so that every epoch has a
        different but reproducible permutation.
    drop_last
        Drop a final partial batch, keeping every batch the same size.
    infinite
        Loop forever instead of stopping after one epoch.
    emit_sample_ids
        Attach the global sample index of each row to the yielded batch, so
        activations keep their provenance.

    Examples
    --------
    >>> source = TensorDataSource(torch.arange(8).reshape(8, 1), batch_size=4, shuffle=False)
    >>> [b["inputs"].flatten().tolist() for b in source]
    [[0, 1, 2, 3], [4, 5, 6, 7]]
    """

    def __init__(
        self,
        data: Tensor | Mapping[str, Tensor],
        *,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
        infinite: bool = False,
        emit_sample_ids: bool = True,
    ) -> None:
        super().__init__(batch_size)
        self._fields: dict[str, Tensor] = (
            {"inputs": data} if isinstance(data, Tensor) else dict(data)
        )
        if not self._fields:
            raise ConfigError("TensorDataSource requires at least one tensor")
        lengths = {int(t.shape[0]) for t in self._fields.values()}
        if len(lengths) != 1:
            raise ConfigError(f"all tensors must share a first dimension, got sizes {lengths}")
        self.num_samples = lengths.pop()
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.infinite = infinite
        self.emit_sample_ids = emit_sample_ids

    def _order(self, epoch: int) -> Tensor:
        if not self.shuffle:
            return torch.arange(self.num_samples)
        generator = torch.Generator().manual_seed(self.seed + epoch)
        return torch.randperm(self.num_samples, generator=generator)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield batches from the current position."""
        if self.drop_last and self.num_samples < self.batch_size:
            raise ConfigError(
                f"batch_size={self.batch_size} exceeds the {self.num_samples} available "
                "sample(s) and drop_last=True, so no batch can ever be produced; lower "
                "batch_size or set drop_last=False"
            )
        while True:
            order = self._order(self._epoch)
            start = self._position
            while start < self.num_samples:
                stop = min(start + self.batch_size, self.num_samples)
                if self.drop_last and stop - start < self.batch_size:
                    break
                index = order[start:stop]
                batch: dict[str, Any] = {k: v[index] for k, v in self._fields.items()}
                if self.emit_sample_ids:
                    batch["sample_ids"] = index.clone()
                self._position = stop
                start = stop
                yield batch
            self._position = 0
            self._epoch += 1
            if not self.infinite:
                return

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        return -(-self.num_samples // self.batch_size)


class IterableDataSource(BaseDataSource):
    """Adapt an arbitrary iterable of ready-made batches.

    Resume works by fast-forwarding: the iterable is replayed from the start
    and the first ``position`` samples are discarded. That is exact for
    deterministic iterables and approximate otherwise, so a warning is emitted
    when a non-restartable iterator is supplied.

    Parameters
    ----------
    batches
        An iterable (not a one-shot iterator, unless ``infinite`` is ``False``
        and resume is not needed) of pre-collated batches.
    batch_size
        Number of samples per batch, used only for position accounting.
    infinite
        Restart the iterable when it is exhausted.
    """

    def __init__(
        self,
        batches: Iterable[Any],
        *,
        batch_size: int,
        infinite: bool = False,
    ) -> None:
        super().__init__(batch_size)
        self._batches = batches
        self.infinite = infinite
        self._restartable = not isinstance(batches, Iterator)
        if not self._restartable:
            _log.warning(
                "IterableDataSource received a one-shot iterator; checkpoint resume will not be "
                "able to replay it. Pass a re-iterable object (list, Dataset, or a callable "
                "wrapped in a generator function) for exact resume."
            )

    def __iter__(self) -> Iterator[Any]:
        """Yield batches from the current position."""
        while True:
            skip = self._position // self.batch_size
            for i, batch in enumerate(self._batches):
                if i < skip:
                    continue
                self._position += self.batch_size
                yield batch
            self._position = 0
            self._epoch += 1
            if not self.infinite or not self._restartable:
                return


class ShardedDataSource(BaseDataSource):
    """Restrict a source to the slice belonging to one distributed rank.

    Rank ``r`` of ``world_size`` ranks keeps batches ``r, r + W, r + 2W, ...``.
    Combined with data-parallel gradient averaging this makes a ``W``-rank run
    consume exactly the same global stream as a single-rank run whose batch
    size is ``W`` times larger.

    Parameters
    ----------
    source
        The underlying source; its batches are consumed by every rank and
        filtered locally, which keeps the global order identical across ranks
        without any collective communication.
    rank
        This process's rank.
    world_size
        Total number of producing processes.
    """

    def __init__(self, source: DataSource, *, rank: int, world_size: int) -> None:
        if not 0 <= rank < world_size:
            raise ConfigError(f"rank {rank} out of range for world_size {world_size}")
        batch_size = getattr(source, "batch_size", 1)
        super().__init__(batch_size)
        self.source = source
        self.rank = rank
        self.world_size = world_size
        # The global batch index, which is what the shard is a function of.
        self._absolute = 0

    def __iter__(self) -> Iterator[Any]:
        """Yield only the batches belonging to this rank."""
        for batch in self.source:
            index = self._absolute
            self._absolute += 1
            if index % self.world_size == self.rank:
                self._position += 1
                yield batch

    def state_dict(self) -> dict[str, Any]:
        """Return this rank's position plus the wrapped source's state.

        ``absolute`` is the load-bearing field. Sharding is a function of the
        *global* batch index, so restoring only the wrapped source's position
        would restart the modulo counter at zero and rotate every rank onto a
        different residue class -- ranks would then train on each other's data
        while each one's uid sequence stayed perfectly contiguous, which is
        invisible to the delivery ledger.
        """
        state = super().state_dict()
        state["source"] = self.source.state_dict()
        state["rank"] = self.rank
        state["world_size"] = self.world_size
        state["absolute"] = self._absolute
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore this rank's position and the wrapped source's state."""
        super().load_state_dict(state)
        saved_world = int(state.get("world_size", self.world_size))
        if saved_world != self.world_size:
            raise ConfigError(
                f"checkpoint was written with world_size={saved_world}; resuming with "
                f"{self.world_size} would change the data stream. Resume with the original "
                "world size, or start a fresh run."
            )
        self._absolute = int(state.get("absolute", 0))
        if "source" in state:
            self.source.load_state_dict(state["source"])
