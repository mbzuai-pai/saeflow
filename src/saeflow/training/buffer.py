"""Row buffering between activation production and optimizer steps.

The backbone produces activations in whatever shape its batch happens to have;
the SAE wants fixed-size row matrices. The buffer bridges the two, and it does
so in a way that is *invariant to the producer's chunking*: given the same
stream of rows, the sequence of training microbatches depends only on the
buffer's own configuration.

That invariance is what makes autotuning safe. The tuner is free to change the
backbone batch size to maximise throughput, because doing so cannot change
which rows the SAE sees, in which order, or in which microbatch.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import torch
from torch import Tensor

from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger

__all__ = ["ActivationBuffer"]

_log = get_logger(__name__)


class ActivationBuffer:
    """Accumulate activation rows and emit fixed-size training microbatches.

    Parameters
    ----------
    batch_size
        Rows per emitted microbatch.
    capacity
        Rows held before a shuffled block is released. Rounded up to a multiple
        of ``batch_size``. Ignored when ``shuffle`` is ``False``.
    shuffle
        Permute each full block before emitting it, decorrelating rows that
        came from the same sample. The permutation is a function of
        ``(seed, block_index)`` only -- never of how the rows arrived -- which
        is what preserves chunk invariance.
    seed
        Seed for the private shuffling generator.
    persist_pending
        Include buffered-but-unemitted rows in :meth:`state_dict`, so that a
        resumed run continues from exactly the same buffer contents. Costs
        ``capacity * d_model`` elements of checkpoint space; set to ``False``
        for very large buffers if approximate resume is acceptable.

    Examples
    --------
    >>> import torch
    >>> buffer = ActivationBuffer(batch_size=2, shuffle=False)
    >>> buffer.extend(torch.arange(6.0).reshape(3, 2))
    >>> [tuple(b.shape) for b in buffer.drain()]
    [(2, 2)]
    >>> buffer.pending
    1
    """

    def __init__(
        self,
        batch_size: int,
        *,
        capacity: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        persist_pending: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ConfigError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = int(batch_size)
        requested = capacity if capacity is not None else batch_size * 8
        if requested < batch_size:
            raise ConfigError(f"capacity ({requested}) must be at least batch_size ({batch_size})")
        # Round up so a released block is always a whole number of microbatches.
        self.capacity = -(-int(requested) // self.batch_size) * self.batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.persist_pending = persist_pending

        self._chunks: list[Tensor] = []
        self._pending = 0
        self._ready: Tensor | None = None
        self._ready_offset = 0
        self._block_index = 0
        self._rows_emitted = 0

    # -- properties --------------------------------------------------------

    @property
    def pending(self) -> int:
        """Rows held but not yet released for training."""
        ready = 0 if self._ready is None else self._ready.shape[0] - self._ready_offset
        return self._pending + ready

    @property
    def rows_emitted(self) -> int:
        """Total rows emitted as training microbatches."""
        return self._rows_emitted

    @property
    def release_threshold(self) -> int:
        """Rows that must accumulate before a block is released."""
        return self.capacity if self.shuffle else self.batch_size

    # -- ingestion ---------------------------------------------------------

    def extend(self, rows: Tensor) -> None:
        """Add rows to the buffer.

        Parameters
        ----------
        rows
            A two-dimensional tensor of shape ``(n, d_model)``.
        """
        if rows.ndim != 2:
            raise ConfigError(f"expected a 2-D row matrix, got shape {tuple(rows.shape)}")
        if rows.shape[0] == 0:
            return
        rows = rows.detach()
        # Restored rows come back on CPU, because that is where checkpoints are
        # written. The first live rows after a resume decide where the buffer
        # actually lives, and torch.cat refuses to mix devices -- on CUDA that
        # raises, on MPS it segfaults. Reconcile here rather than at the cat.
        self._align_to(rows.device)
        self._chunks.append(rows)
        self._pending += int(rows.shape[0])

    def _align_to(self, device: torch.device) -> None:
        """Move any buffered rows onto ``device``."""
        if self._ready is not None and self._ready.device != device:
            self._ready = self._ready.to(device)
        if self._chunks and self._chunks[0].device != device:
            self._chunks = [chunk.to(device) for chunk in self._chunks]

    def _release_block(self) -> None:
        """Move ``release_threshold`` rows from the staging area to the ready block."""
        take = self.release_threshold
        merged = torch.cat(self._chunks, dim=0) if len(self._chunks) > 1 else self._chunks[0]
        block, remainder = merged[:take], merged[take:]
        # ``remainder`` is a view of ``merged``; keeping it would pin the whole
        # concatenated allocation until the next release. Copy the leftover
        # rows so the block's storage is freed as soon as it is consumed.
        self._chunks = [remainder.clone()] if remainder.shape[0] else []
        self._pending = int(remainder.shape[0])

        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self._block_index)
            order = torch.randperm(block.shape[0], generator=generator).to(block.device)
            block = block[order]
        self._block_index += 1
        self._ready = block
        self._ready_offset = 0

    def _next_from_ready(self) -> Tensor | None:
        if self._ready is None:
            return None
        start = self._ready_offset
        stop = start + self.batch_size
        if stop > self._ready.shape[0]:
            self._ready = None
            self._ready_offset = 0
            return None
        self._ready_offset = stop
        if stop == self._ready.shape[0]:
            batch = self._ready[start:stop]
            self._ready = None
            self._ready_offset = 0
            return batch
        return self._ready[start:stop]

    # -- emission ----------------------------------------------------------

    def pop(self) -> Tensor | None:
        """Return the next full microbatch, or ``None`` if not enough rows.

        Returns
        -------
        torch.Tensor or None
            A tensor of shape ``(batch_size, d_model)``.
        """
        batch = self._next_from_ready()
        if batch is None and self._pending >= self.release_threshold:
            self._release_block()
            batch = self._next_from_ready()
        if batch is not None:
            self._rows_emitted += int(batch.shape[0])
        return batch

    @property
    def available_batches(self) -> int:
        """How many full microbatches :meth:`drain` would yield right now."""
        ready = 0 if self._ready is None else self._ready.shape[0] - self._ready_offset
        per_block = self.release_threshold // self.batch_size
        return ready // self.batch_size + (self._pending // self.release_threshold) * per_block

    def drain(self) -> Iterator[Tensor]:
        """Yield every full microbatch currently available.

        Yields
        ------
        torch.Tensor
            Microbatches of shape ``(batch_size, d_model)``.
        """
        while (batch := self.pop()) is not None:
            yield batch

    def flush(self) -> Tensor | None:
        """Return all remaining rows, including a final partial microbatch.

        Call at the very end of a run. Using it mid-run would break chunk
        invariance, so it is deliberately separate from :meth:`drain`.

        Returns
        -------
        torch.Tensor or None
            The remaining rows, or ``None`` if the buffer is empty.
        """
        parts: list[Tensor] = []
        if self._ready is not None and self._ready_offset < self._ready.shape[0]:
            parts.append(self._ready[self._ready_offset :])
        parts.extend(self._chunks)
        self._ready = None
        self._ready_offset = 0
        self._chunks = []
        self._pending = 0
        if not parts:
            return None
        out = torch.cat(parts, dim=0)
        self._rows_emitted += int(out.shape[0])
        return out

    def clear(self) -> None:
        """Discard buffered rows without emitting them."""
        self._chunks = []
        self._pending = 0
        self._ready = None
        self._ready_offset = 0

    # -- serialisation -----------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Snapshot the buffer for checkpointing."""
        state: dict[str, Any] = {
            "batch_size": self.batch_size,
            "capacity": self.capacity,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "block_index": self._block_index,
            "rows_emitted": self._rows_emitted,
            "persist_pending": self.persist_pending,
        }
        if self.persist_pending:
            parts: list[Tensor] = []
            if self._ready is not None and self._ready_offset < self._ready.shape[0]:
                parts.append(self._ready[self._ready_offset :].cpu())
            parts.extend(chunk.cpu() for chunk in self._chunks)
            state["pending_rows"] = torch.cat(parts, dim=0) if parts else None
            # Rows already permuted into the ready block must not be reshuffled
            # on resume, so remember how many of the restored rows are ready.
            state["ready_rows"] = (
                0 if self._ready is None else int(self._ready.shape[0] - self._ready_offset)
            )
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a snapshot produced by :meth:`state_dict`.

        The geometry fields -- ``batch_size``, ``capacity``, ``shuffle``,
        ``seed`` -- are compared rather than applied. Changing them between runs
        is legitimate, but it silently changes which rows end up in which
        microbatch, so the resumed run is no longer a continuation of the old
        one. Say so instead of pretending otherwise.
        """
        changed = [
            f"{field}: {state[field]!r} -> {getattr(self, field)!r}"
            for field in ("batch_size", "capacity", "shuffle", "seed")
            if field in state and state[field] != getattr(self, field)
        ]
        if changed:
            _log.warning(
                "activation buffer geometry changed since the checkpoint (%s); the resumed "
                "run will group rows into microbatches differently and is not a bit-exact "
                "continuation",
                ", ".join(changed),
            )
        self._block_index = int(state.get("block_index", 0))
        self._rows_emitted = int(state.get("rows_emitted", 0))
        self.clear()
        rows = state.get("pending_rows")
        if rows is None:
            return
        ready_rows = int(state.get("ready_rows", 0))
        if ready_rows:
            self._ready = rows[:ready_rows]
            self._ready_offset = 0
        remainder = rows[ready_rows:]
        if remainder.shape[0]:
            self._chunks = [remainder]
            self._pending = int(remainder.shape[0])

    def __repr__(self) -> str:
        return (
            f"ActivationBuffer(batch_size={self.batch_size}, capacity={self.capacity}, "
            f"shuffle={self.shuffle}, pending={self.pending})"
        )
