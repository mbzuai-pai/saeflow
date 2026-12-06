"""Deciding which rank produces activations and which rank trains which SAE.

Two parallel dimensions exist, and they answer different bottlenecks:

``replicated``
    Every rank runs a backbone replica over its own data shard and hosts a
    replica of every SAE; gradients are averaged. Scales activation
    production linearly. A ``W``-rank run is semantically identical to a
    single-rank run with ``W`` times the batch size.

``sharded``
    One rank runs the backbone and broadcasts activations; the SAEs are
    partitioned across the remaining ranks, each owning its trainers outright.
    No gradient synchronisation is needed, and a ``W``-rank run is identical to
    a single-rank run at the *same* batch size. This is the mode for "one
    expensive backbone, many autoencoders".

The right choice depends on which side is the bottleneck, which is why
``"auto"`` picks by comparing the number of trainers against the world size.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger
from saeflow.distributed.context import DistributedContext

__all__ = ["ParallelMode", "PlacementPlan", "plan_placement"]

_log = get_logger(__name__)

ParallelMode = Literal["replicated", "sharded", "auto"]


@dataclass(frozen=True)
class PlacementPlan:
    """Which ranks produce activations, and where each trainer lives.

    Parameters
    ----------
    mode
        The resolved parallel mode; never ``"auto"``.
    world_size
        Number of participating processes.
    producer_ranks
        Ranks that run a backbone.
    assignments
        Trainer name to the ranks that host it. In ``replicated`` mode every
        trainer maps to every rank; in ``sharded`` mode to exactly one.
    """

    mode: Literal["replicated", "sharded"]
    world_size: int
    producer_ranks: tuple[int, ...]
    assignments: Mapping[str, tuple[int, ...]] = field(default_factory=dict)

    def trainers_for(self, rank: int) -> tuple[str, ...]:
        """Return the trainer names hosted by ``rank``."""
        return tuple(name for name, ranks in self.assignments.items() if rank in ranks)

    def writer_for(self, name: str) -> int:
        """Return the rank responsible for persisting the trainer ``name``.

        The lowest-numbered owner writes it. In ``replicated`` mode every rank
        holds an identical copy, so that is always rank 0 and the checkpoint
        carries one copy. In ``sharded`` mode the owners are disjoint, so each
        rank writes its own -- which is the only way the checkpoint ends up
        containing every autoencoder.
        """
        ranks = self.assignments.get(name, ())
        return min(ranks) if ranks else 0

    def produces(self, rank: int) -> bool:
        """Whether ``rank`` runs a backbone."""
        return rank in self.producer_ranks

    def replicas(self, name: str) -> int:
        """Return the number of ranks hosting the trainer ``name``."""
        return len(self.assignments.get(name, ()))

    @property
    def needs_gradient_sync(self) -> bool:
        """Whether any trainer is replicated and therefore needs averaging."""
        return any(len(ranks) > 1 for ranks in self.assignments.values())

    @property
    def needs_broadcast(self) -> bool:
        """Whether activations must be transported between ranks."""
        return self.mode == "sharded" and self.world_size > 1

    def describe(self) -> str:
        """Return a human-readable summary of the plan."""
        lines = [
            f"placement: mode={self.mode}, world_size={self.world_size}, "
            f"producers={list(self.producer_ranks)}"
        ]
        for rank in range(self.world_size):
            hosted = self.trainers_for(rank)
            role = "backbone" if self.produces(rank) else "-"
            lines.append(f"  rank {rank}: {role:9s} trainers={list(hosted)}")
        return "\n".join(lines)


def plan_placement(
    trainer_names: Sequence[str],
    *,
    context: DistributedContext | None = None,
    mode: ParallelMode = "auto",
    num_producers: int | None = None,
) -> PlacementPlan:
    """Decide the parallel layout for a run.

    Parameters
    ----------
    trainer_names
        Names of the trainers to place, in a deterministic order. Every rank
        must pass the same list, or ranks will disagree about the plan.
    context
        The distributed context. ``None`` means a single-process run.
    mode
        ``"replicated"``, ``"sharded"``, or ``"auto"``.
    num_producers
        Number of backbone ranks in ``sharded`` mode. Defaults to 1.

    Returns
    -------
    PlacementPlan
        The resolved plan.

    Raises
    ------
    ConfigError
        If the requested mode cannot be satisfied.

    Examples
    --------
    >>> plan = plan_placement(["a", "b"], mode="replicated")
    >>> plan.mode, plan.producer_ranks, plan.assignments["a"]
    ('replicated', (0,), (0,))
    """
    ctx = context or DistributedContext.single_process()
    world = max(1, ctx.world_size)
    names = list(trainer_names)
    if not names:
        raise ConfigError("cannot plan a placement with no trainers")

    resolved: Literal["replicated", "sharded"]
    if mode == "auto":
        # Sharding only pays off once there are enough autoencoders to keep the
        # non-producer ranks busy; otherwise replicate and scale the backbone.
        resolved = "sharded" if world > 1 and len(names) >= 2 * (world - 1) else "replicated"
    else:
        resolved = mode

    if resolved == "replicated":
        all_ranks = tuple(range(world))
        return PlacementPlan(
            mode="replicated",
            world_size=world,
            producer_ranks=all_ranks,
            assignments=dict.fromkeys(names, all_ranks),
        )

    producers = num_producers or 1
    if producers < 1 or (producers >= world and world > 1):
        raise ConfigError(
            f"sharded mode needs 1 <= num_producers < world_size, got {producers} with "
            f"world_size={world}"
        )
    if world == 1:
        return PlacementPlan(
            mode="sharded",
            world_size=1,
            producer_ranks=(0,),
            assignments=dict.fromkeys(names, (0,)),
        )

    consumer_ranks = [r for r in range(world) if r >= producers]
    if len(names) < len(consumer_ranks):
        _log.warning(
            "sharded mode has %d trainer(s) for %d consumer rank(s); %d rank(s) will idle. "
            "Use mode='replicated' or add more autoencoders.",
            len(names),
            len(consumer_ranks),
            len(consumer_ranks) - len(names),
        )
    assignments = {name: (consumer_ranks[i % len(consumer_ranks)],) for i, name in enumerate(names)}
    return PlacementPlan(
        mode="sharded",
        world_size=world,
        producer_ranks=tuple(range(producers)),
        assignments=assignments,
    )
