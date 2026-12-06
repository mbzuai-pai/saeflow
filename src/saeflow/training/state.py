"""Trainer bookkeeping."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = ["TrainerState"]


@dataclass
class TrainerState:
    """Counters describing a trainer's progress.

    Separated from the trainer itself so that a checkpoint can be inspected,
    compared, and reported on without instantiating models.

    Parameters
    ----------
    step
        Optimizer steps completed.
    rows_trained
        Activation vectors that have contributed to a gradient update.
    rows_consumed
        Activation vectors received from the router, including rows still
        sitting in the buffer.
    batches_consumed
        Activation batches received from the router.
    wall_seconds
        Cumulative wall-clock time spent inside training steps.
    """

    step: int = 0
    rows_trained: int = 0
    rows_consumed: int = 0
    batches_consumed: int = 0
    wall_seconds: float = 0.0

    @property
    def rows_per_second(self) -> float:
        """Training throughput in activation vectors per second."""
        return self.rows_trained / self.wall_seconds if self.wall_seconds > 0 else 0.0

    def state_dict(self) -> dict[str, Any]:
        """Return the counters as a plain dict."""
        return asdict(self)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore counters from :meth:`state_dict`."""
        for key in ("step", "rows_trained", "rows_consumed", "batches_consumed"):
            setattr(self, key, int(state.get(key, 0)))
        self.wall_seconds = float(state.get("wall_seconds", 0.0))

    def summary(self) -> dict[str, float]:
        """Return the counters as loggable floats."""
        return {
            "train/step": float(self.step),
            "train/rows_trained": float(self.rows_trained),
            "train/rows_consumed": float(self.rows_consumed),
            "train/rows_per_second": self.rows_per_second,
        }
