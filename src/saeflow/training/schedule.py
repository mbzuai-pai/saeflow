"""Scalar schedules for learning rates and loss coefficients.

Schedules are plain functions of the step count, not stateful objects that must
be stepped in the right order. That makes them trivially resumable: a run
restored at step 5000 computes the same value as an uninterrupted run, with no
scheduler state to synchronise.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from saeflow._internal.errors import ConfigError
from saeflow._internal.registry import Registry

__all__ = [
    "SCHEDULES",
    "ConstantSchedule",
    "CosineSchedule",
    "LinearSchedule",
    "Schedule",
    "WarmupCosineSchedule",
    "build_schedule",
]

SCHEDULES: Registry[type[Schedule]] = Registry("schedule")


class Schedule(ABC):
    """Base class for scalar schedules."""

    @abstractmethod
    def value(self, step: int) -> float:
        """Return the scheduled value at ``step``.

        Parameters
        ----------
        step
            Zero-based optimizer step.

        Returns
        -------
        float
            The scheduled value.
        """

    def __call__(self, step: int) -> float:
        """Return the scheduled value at ``step``."""
        return self.value(step)

    def config(self) -> dict[str, Any]:
        """Return a rebuildable description of this schedule."""
        return {"name": type(self).__name__}

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.config().items() if k != "name")
        return f"{type(self).__name__}({args})"


@SCHEDULES.register("constant")
class ConstantSchedule(Schedule):
    """A constant value.

    Parameters
    ----------
    value
        The value returned at every step.
    """

    def __init__(self, value: float) -> None:
        self._value = float(value)

    def value(self, step: int) -> float:
        """Return the constant value."""
        return self._value

    def config(self) -> dict[str, Any]:
        """Return a rebuildable description of this schedule."""
        return {"name": "constant", "value": self._value}


@SCHEDULES.register("linear")
class LinearSchedule(Schedule):
    """Linear interpolation from ``start`` to ``end`` over ``steps``.

    Parameters
    ----------
    start
        Value at step 0.
    end
        Value at ``steps`` and beyond.
    steps
        Number of steps the ramp spans. Must be positive.

    Examples
    --------
    >>> schedule = LinearSchedule(0.0, 1.0, steps=10)
    >>> schedule(0), schedule(5), schedule(20)
    (0.0, 0.5, 1.0)
    """

    def __init__(self, start: float, end: float, *, steps: int) -> None:
        if steps < 1:
            raise ConfigError(f"steps must be >= 1, got {steps}")
        self.start = float(start)
        self.end = float(end)
        self.steps = int(steps)

    def value(self, step: int) -> float:
        """Return the interpolated value at ``step``."""
        fraction = min(max(step / self.steps, 0.0), 1.0)
        return self.start + (self.end - self.start) * fraction

    def config(self) -> dict[str, Any]:
        """Return a rebuildable description of this schedule."""
        return {"name": "linear", "start": self.start, "end": self.end, "steps": self.steps}


@SCHEDULES.register("cosine")
class CosineSchedule(Schedule):
    """Cosine decay from ``start`` to ``end`` over ``steps``.

    Parameters
    ----------
    start
        Value at step 0.
    end
        Value at ``steps`` and beyond.
    steps
        Number of steps the decay spans.
    """

    def __init__(self, start: float, end: float, *, steps: int) -> None:
        if steps < 1:
            raise ConfigError(f"steps must be >= 1, got {steps}")
        self.start = float(start)
        self.end = float(end)
        self.steps = int(steps)

    def value(self, step: int) -> float:
        """Return the decayed value at ``step``."""
        fraction = min(max(step / self.steps, 0.0), 1.0)
        return self.end + 0.5 * (self.start - self.end) * (1 + math.cos(math.pi * fraction))

    def config(self) -> dict[str, Any]:
        """Return a rebuildable description of this schedule."""
        return {"name": "cosine", "start": self.start, "end": self.end, "steps": self.steps}


@SCHEDULES.register("warmup_cosine")
class WarmupCosineSchedule(Schedule):
    """Linear warmup followed by cosine decay.

    The default learning-rate shape for SAE training: a short warmup keeps the
    first few hundred steps from destabilising the decoder, and the decay
    sharpens the final solution.

    Parameters
    ----------
    peak
        Value at the end of warmup.
    total_steps
        Total training steps.
    warmup_steps
        Steps spent ramping from ``start`` to ``peak``.
    start
        Value at step 0.
    end
        Value at ``total_steps``.

    Examples
    --------
    >>> schedule = WarmupCosineSchedule(1.0, total_steps=100, warmup_steps=10)
    >>> round(schedule(0), 3), round(schedule(10), 3), round(schedule(100), 3)
    (0.0, 1.0, 0.0)
    """

    def __init__(
        self,
        peak: float,
        *,
        total_steps: int,
        warmup_steps: int = 0,
        start: float = 0.0,
        end: float = 0.0,
    ) -> None:
        if total_steps < 1:
            raise ConfigError(f"total_steps must be >= 1, got {total_steps}")
        if warmup_steps < 0 or warmup_steps > total_steps:
            raise ConfigError(
                f"warmup_steps must be in [0, total_steps={total_steps}], got {warmup_steps}"
            )
        self.peak = float(peak)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.start = float(start)
        self.end = float(end)

    def value(self, step: int) -> float:
        """Return the scheduled value at ``step``."""
        if step < self.warmup_steps:
            return self.start + (self.peak - self.start) * (step / max(self.warmup_steps, 1))
        decay_steps = max(self.total_steps - self.warmup_steps, 1)
        fraction = min((step - self.warmup_steps) / decay_steps, 1.0)
        return self.end + 0.5 * (self.peak - self.end) * (1 + math.cos(math.pi * fraction))

    def config(self) -> dict[str, Any]:
        """Return a rebuildable description of this schedule."""
        return {
            "name": "warmup_cosine",
            "peak": self.peak,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "start": self.start,
            "end": self.end,
        }


def build_schedule(spec: Schedule | float | int | Mapping[str, Any] | None) -> Schedule:
    """Build a schedule from a configuration value.

    Parameters
    ----------
    spec
        An existing schedule, a number (yielding :class:`ConstantSchedule`), a
        mapping with a ``"name"`` key, or ``None`` (yielding a constant zero).

    Returns
    -------
    Schedule
        The constructed schedule.

    Examples
    --------
    >>> build_schedule(3e-4)
    ConstantSchedule(value=0.0003)
    >>> build_schedule({"name": "linear", "start": 0, "end": 1, "steps": 5})
    LinearSchedule(start=0.0, end=1.0, steps=5)
    """
    if isinstance(spec, Schedule):
        return spec
    if spec is None:
        return ConstantSchedule(0.0)
    if isinstance(spec, int | float):
        return ConstantSchedule(float(spec))
    kwargs = dict(spec)
    name = kwargs.pop("name", None) or kwargs.pop("type", None)
    if name is None:
        raise ConfigError(f"schedule spec {spec!r} needs a 'name' key")
    return SCHEDULES.get(str(name))(**kwargs)
