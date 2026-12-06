"""Process-group setup and the collectives SAEFlow needs.

Only four collectives are used anywhere in the library: broadcast (to make
every rank start from identical weights), gradient averaging (to make a
``W``-rank run equivalent to a single-rank run with ``W`` times the batch),
statistics reduction, and barriers. Keeping the surface that small is what
makes single-GPU and multi-GPU semantics comparable in a test.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from saeflow._internal.errors import DistributedError
from saeflow._internal.logging_utils import get_logger

__all__ = ["DistributedContext", "distributed_session"]

_log = get_logger(__name__)

# A rank unwinding an exception should not wait out a full collective timeout
# for peers that will never arrive.
_SHUTDOWN_BARRIER_SECONDS = 30.0


@dataclass(frozen=True)
class DistributedContext:
    """Describes this process's place in the job.

    Parameters
    ----------
    rank
        Global rank.
    world_size
        Total number of processes.
    local_rank
        Rank within the node, used to pick the accelerator.
    backend
        ``"nccl"`` on CUDA/ROCm, ``"gloo"`` on CPU.
    initialized
        Whether a process group is active. A single-process run keeps this
        ``False`` and every collective becomes a no-op, so the same code path
        serves both cases.
    """

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    backend: str = "gloo"
    initialized: bool = False
    #: Lazily created process groups, keyed by purpose. A dict so the context
    #: can stay frozen: the cache is mutated, never rebound.
    _groups: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    # -- construction ------------------------------------------------------

    @classmethod
    def single_process(cls) -> DistributedContext:
        """Return a context describing a non-distributed run."""
        return cls()

    @classmethod
    def from_env(
        cls, *, backend: str | None = None, timeout_seconds: int = 3600
    ) -> DistributedContext:
        """Initialise a process group from ``torchrun`` environment variables.

        Parameters
        ----------
        backend
            Override the auto-selected backend.
        timeout_seconds
            Collective timeout. The default is deliberately long: activation
            production can stall a rank for minutes behind a slow backbone
            without anything being wrong.

        Returns
        -------
        DistributedContext
            An initialised context, or a single-process context when the
            environment does not describe a distributed job.
        """
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            return cls.single_process()

        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(torch.cuda.device_count(), 1)))
        if world_size == 1:
            return cls(rank=0, world_size=1, local_rank=local_rank)

        chosen = backend or ("nccl" if torch.cuda.is_available() else "gloo")
        if not dist.is_available():  # pragma: no cover - build-dependent
            raise DistributedError("torch.distributed is not available in this build")
        if not dist.is_initialized():
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
            dist.init_process_group(
                backend=chosen,
                timeout=timedelta(seconds=timeout_seconds),
            )
        _log.info("initialised %s process group: rank %d/%d", chosen, rank, world_size)
        # Built here, on one thread, before any producer thread exists. Creating
        # it on first use instead means calling new_group() while the activation
        # broadcast is in flight, and NCCL communicator creation is itself an
        # ordered collective -- which deadlocks. Gloo, so a scalar reduction runs
        # on the CPU and cannot contend with RCCL for the device at all.
        groups = {"control": dist.new_group(backend="gloo")}
        return cls(
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            backend=chosen,
            initialized=True,
            _groups=groups,
        )

    # -- properties --------------------------------------------------------

    @property
    def is_main(self) -> bool:
        """Whether this is rank 0."""
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        """Whether more than one process participates."""
        return self.initialized and self.world_size > 1

    def collective_device(self) -> torch.device:
        """Return the device collectives must run on.

        This is not always the compute device. NCCL requires CUDA tensors;
        gloo requires CPU ones and cannot fall back, so a run computing on MPS
        (or on CUDA with a gloo group) has to stage collective payloads through
        CPU. Callers should allocate control tensors here and move payloads
        here before reducing.

        Returns
        -------
        torch.device
            ``cuda:{local_rank}`` for NCCL, ``cpu`` otherwise.
        """
        if self.backend == "nccl" and torch.cuda.is_available():
            return torch.device(f"cuda:{self.local_rank}")
        return torch.device("cpu")

    def device(self, prefer: str | torch.device | None = None) -> torch.device:
        """Return the device this rank should use.

        Parameters
        ----------
        prefer
            An explicit device override.

        Returns
        -------
        torch.device
            ``cuda:{local_rank}`` on an accelerator host, otherwise the
            preferred or default device.
        """
        if prefer is not None:
            return torch.device(prefer)
        if torch.cuda.is_available():
            return torch.device(f"cuda:{self.local_rank}")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    # -- collectives -------------------------------------------------------

    def barrier(self) -> None:
        """Synchronise every rank. No-op when not distributed.

        On the control group, like the other coordination collectives. A barrier
        is issued from the training loop, and in sharded placement the
        activation broadcast is issued from the producer *thread* -- sharing the
        default group lets the two interleave differently on different ranks and
        wedge the job. Checkpointing barriers three times, so this is the call
        that most often finds the race: eight GPUs at 100%, an empty staging
        directory, and no further output.
        """
        if self.is_distributed:
            dist.barrier(group=self.control_group())

    @torch.no_grad()
    def broadcast_module_(self, module: nn.Module, *, src: int = 0) -> None:
        """Copy ``src``'s parameters and buffers to every rank, in place.

        Parameters
        ----------
        module
            The module to synchronise.
        src
            Rank to broadcast from.
        """
        if not self.is_distributed:
            return
        for tensor in list(module.parameters()) + list(module.buffers()):
            if tensor.data.is_contiguous():
                dist.broadcast(tensor.data, src=src)
            else:
                # NCCL/RCCL reject non-contiguous tensors; stage through a
                # contiguous copy rather than failing mid-run.
                staged = tensor.data.contiguous()
                dist.broadcast(staged, src=src)
                tensor.data.copy_(staged)

    @torch.no_grad()
    def average_gradients_(self, module: nn.Module) -> None:
        """Average gradients across ranks, in place.

        With equal per-rank batch sizes this makes the update identical to a
        single-process run whose batch is the concatenation of every rank's --
        the equivalence the distributed test suite asserts.

        Parameters
        ----------
        module
            The module whose ``.grad`` tensors are reduced.
        """
        if not self.is_distributed:
            return
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        if not grads:
            return
        # One collective over a single flat buffer rather than one per
        # parameter: these tensors are small and the cost is latency, not bytes.
        flat = torch.cat([grad.reshape(-1) for grad in grads])  # always contiguous
        transport = self.collective_device()
        staged = flat if flat.device == transport else flat.to(transport)
        dist.all_reduce(staged, op=dist.ReduceOp.SUM)
        staged /= self.world_size
        if staged is not flat:
            flat = staged.to(flat.device)
        offset = 0
        for grad in grads:
            size = grad.numel()
            grad.copy_(flat[offset : offset + size].view_as(grad))
            offset += size

    def average_buffers_(self, module: nn.Module) -> None:
        """Average a replicated module's floating-point buffers in place.

        Gradient averaging keeps the *parameters* identical across replicas, but
        buffers are updated in the forward pass from local data only -- a
        BatchTopK inference threshold, say -- and would otherwise drift apart
        until every replica evaluated differently.
        """
        if not self.is_distributed:
            return
        buffers = [b for b in module.buffers() if b.is_floating_point() and b.numel()]
        if not buffers:
            return
        for buffer in buffers:
            staged = buffer.detach().to(self.collective_device()).contiguous()
            dist.all_reduce(staged, op=dist.ReduceOp.SUM)
            buffer.copy_(staged.div_(self.world_size).to(buffer.dtype))

    def control_group(self) -> Any:
        """Return a process group reserved for control-plane collectives.

        Collectives must be issued in the same order on every rank. The data
        plane already breaks that assumption by design: in sharded placement the
        activation broadcast runs on the producer *thread* while the training
        loop runs on the main one, so a control collective sharing the default
        group can interleave with the broadcast differently on different ranks
        and deadlock the job with every GPU pinned at 100%.

        Small coordination reductions -- has any rank been asked to stop, how
        many optimizer steps can every replica take -- therefore go through
        their own group, where they can only ever meet each other.

        Returns
        -------
        object or None
            The dedicated group, or ``None`` in a single process.
        """
        if not self.is_distributed:
            return None
        if "control" not in self._groups:
            # from_env builds it eagerly; this covers a context assembled some
            # other way. Still single-threaded at first use in that case.
            self._groups["control"] = dist.new_group(backend="gloo")
        return self._groups["control"]

    def all_reduce_scalars(
        self, values: Mapping[str, float], *, op: str = "mean", group: Any = None
    ) -> dict[str, float]:
        """Reduce a dict of scalars across ranks.

        Parameters
        ----------
        values
            Scalars to reduce. Every rank must pass the same keys.
        op
            ``"mean"``, ``"sum"``, ``"min"``, or ``"max"``.
        group
            Process group to reduce over. Pass :meth:`control_group` for
            coordination reductions that must not interleave with the
            activation broadcast.

        Returns
        -------
        dict of str to float
            The reduced scalars, identical on every rank.
        """
        if not self.is_distributed or not values:
            return dict(values)
        keys = sorted(values)
        # The device follows the group's backend, not the job's: the control
        # group is gloo even in an NCCL job, and gloo cannot reduce on a GPU.
        device = (
            torch.device("cpu")
            if group is not None and dist.get_backend(group) == "gloo"
            else self.collective_device()
        )
        tensor = torch.tensor([values[k] for k in keys], dtype=torch.float64, device=device)
        reduce_op = {
            "mean": dist.ReduceOp.SUM,
            "sum": dist.ReduceOp.SUM,
            "min": dist.ReduceOp.MIN,
            "max": dist.ReduceOp.MAX,
        }
        if op not in reduce_op:
            raise DistributedError(f"unsupported reduction {op!r}")
        dist.all_reduce(tensor, op=reduce_op[op], group=group)
        if op == "mean":
            tensor /= self.world_size
        return dict(zip(keys, tensor.tolist(), strict=True))

    def gather_object(self, obj: Any) -> list[Any]:
        """Collect one Python object per rank.

        Parameters
        ----------
        obj
            This rank's contribution.

        Returns
        -------
        list
            One entry per rank, ordered by rank.
        """
        if not self.is_distributed:
            return [obj]
        bucket: list[Any] = [None] * self.world_size
        dist.all_gather_object(bucket, obj)
        return bucket

    @torch.no_grad()
    def shutdown(self) -> None:
        """Destroy the process group if this context created one.

        The parting barrier is best-effort and short. ``shutdown()`` runs in
        ``finally`` blocks, including the one unwinding a rank that has just
        raised, and in that case the other ranks are never going to arrive.
        Blocking on the full collective timeout there would replace a real
        traceback with an unrelated timeout from an unrelated collective.
        """
        if not (self.initialized and dist.is_initialized()):
            return
        try:
            work = dist.barrier(async_op=True)
            if work is not None:
                work.wait(timedelta(seconds=_SHUTDOWN_BARRIER_SECONDS))
        except Exception:
            _log.debug("parting barrier did not complete; tearing the process group down anyway")
        finally:
            dist.destroy_process_group()

    def __repr__(self) -> str:
        return (
            f"DistributedContext(rank={self.rank}/{self.world_size}, "
            f"local_rank={self.local_rank}, backend={self.backend!r}, "
            f"initialized={self.initialized})"
        )


@contextmanager
def distributed_session(
    *, backend: str | None = None, timeout_seconds: int = 3600
) -> Iterator[DistributedContext]:
    """Initialise a process group and tear it down on exit.

    Parameters
    ----------
    backend
        Override the auto-selected backend.
    timeout_seconds
        Collective timeout.

    Yields
    ------
    DistributedContext
        The active context.

    Examples
    --------
    >>> with distributed_session() as ctx:  # doctest: +SKIP
    ...     print(ctx.rank, ctx.world_size)
    """
    ctx = DistributedContext.from_env(backend=backend, timeout_seconds=timeout_seconds)
    try:
        yield ctx
    finally:
        ctx.shutdown()
