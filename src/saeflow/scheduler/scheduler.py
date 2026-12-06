"""Execution scheduling: the knobs that decide how fast a run goes.

The scheduler owns the parameters that decide *how fast* a run goes without
deciding *what* it computes: producer batch size, queue depth, runtime mode,
and the router's copy policy. Keeping them in one object is what lets the
autotuner search them safely -- everything the scheduler can change is, by
construction, semantically inert.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import torch

from saeflow._internal.device import resolve_optional_device
from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger

__all__ = ["ExecutionPlan", "Scheduler"]

_log = get_logger(__name__)

#: Dotted configuration key to :class:`ExecutionPlan` field. One map, read in
#: both directions, so the two cannot drift apart.
_KEYS: dict[str, str] = {
    "data.batch_size": "data_batch_size",
    "runtime.queue_depth": "queue_depth",
    "runtime.mode": "runtime_mode",
    "runtime.copy_mode": "copy_mode",
}


@dataclass(frozen=True)
class ExecutionPlan:
    """The throughput knobs for one run.

    Parameters
    ----------
    data_batch_size
        Samples per backbone forward pass.
    queue_depth
        Producer steps buffered ahead in the asynchronous runtime.
    runtime_mode
        ``"sync"`` or ``"async"``.
    copy_mode
        Router copy policy.

    Notes
    -----
    None of these fields changes training results, with one condition attached
    to ``data_batch_size``. Rows reach each SAE in the same order and the same
    microbatches regardless of how they were produced, because
    :class:`~saeflow.training.buffer.ActivationBuffer` re-chunks the row stream
    independently of the producer's batching. The condition is a stateful
    transform: a running normalisation applies whatever estimate it held when a
    row arrived, so regrouping the rows moves the early scaling. See
    :meth:`~saeflow.profiling.autotune.AutoTuner.safe_keys_for`.
    """

    data_batch_size: int = 8
    queue_depth: int = 2
    runtime_mode: str = "sync"
    copy_mode: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return the plan as a plain dict, keyed by dotted configuration key."""
        return {key: getattr(self, field) for key, field in _KEYS.items()}

    def with_values(self, values: Mapping[str, Any]) -> ExecutionPlan:
        """Return a copy with the given dotted keys replaced.

        Parameters
        ----------
        values
            Mapping of dotted key (as in :meth:`as_dict`) to new value.

        Returns
        -------
        ExecutionPlan
            The updated plan.

        Raises
        ------
        ConfigError
            If a key is not one of the schedulable knobs.
        """
        changes: dict[str, Any] = {}
        for key, value in values.items():
            if key not in _KEYS:
                raise ConfigError(
                    f"{key!r} is not a schedulable knob; schedulable keys are {sorted(_KEYS)}"
                )
            changes[_KEYS[key]] = value
        return replace(self, **changes)


class Scheduler:
    """Hold and validate the execution plan for a run.

    Parameters
    ----------
    plan
        The initial plan.
    device
        Device the run places work on. Recorded for reporting; the scheduler
        does not move anything itself.

    Examples
    --------
    >>> Scheduler(ExecutionPlan(data_batch_size=16, queue_depth=4)).plan.queue_depth
    4
    """

    def __init__(
        self,
        plan: ExecutionPlan | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        self.plan = plan or ExecutionPlan()
        self.device = resolve_optional_device(device)

    def update(self, values: Mapping[str, Any]) -> ExecutionPlan:
        """Apply dotted-key overrides to the plan and return the result."""
        self.plan = self.plan.with_values(values)
        return self.plan

    def __repr__(self) -> str:
        return f"Scheduler(plan={self.plan}, device={self.device})"
