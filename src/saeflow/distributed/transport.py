"""Moving activation batches between ranks.

In sharded mode the producing rank holds activations that every consumer rank
needs. Broadcasting them is the one place SAEFlow moves large tensors across
the wire, so the implementation avoids per-step pickling: a small fixed-width
integer header carries shape, dtype, and which provenance fields are present,
and the payload tensors follow as raw collectives.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import torch
import torch.distributed as dist
from torch import Tensor

from saeflow._internal.errors import DistributedError
from saeflow.activation.batch import ActivationBatch
from saeflow.activation.runtime import ActivationProducer
from saeflow.distributed.context import DistributedContext

__all__ = ["BroadcastProducer", "broadcast_batch"]

#: Dtypes that can cross the wire, in a fixed order shared by every rank.
_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float64,
    torch.int64,
    torch.int32,
    torch.bool,
)

#: Provenance tensors carried alongside ``values``, in a fixed order.
_PROVENANCE: tuple[str, ...] = ("sample_ids", "token_ids", "attention_mask", "timesteps")

#: Header layout: uid, ndim, 4 shape slots, dtype index, 4 provenance flags,
#: 2 spatial-shape slots. Fixed width so every rank can allocate before the
#: broadcast arrives.
_MAX_DIMS = 4
_HEADER_LEN = 1 + 1 + _MAX_DIMS + 1 + len(_PROVENANCE) + 2


def _encode_header(batch: ActivationBatch) -> list[int]:
    shape = list(batch.values.shape)
    if len(shape) > _MAX_DIMS:
        raise DistributedError(
            f"activation tensors with more than {_MAX_DIMS} dimensions cannot be broadcast "
            f"(got {tuple(shape)}); flatten in the backbone adapter first"
        )
    if batch.values.dtype not in _DTYPES:
        raise DistributedError(f"dtype {batch.values.dtype} is not supported by the transport")
    padded = shape + [0] * (_MAX_DIMS - len(shape))
    flags = [int(getattr(batch, name) is not None) for name in _PROVENANCE]
    spatial = list(batch.spatial_shape) if batch.spatial_shape else [0, 0]
    return [batch.uid, len(shape), *padded, _DTYPES.index(batch.values.dtype), *flags, *spatial]


def broadcast_batch(
    batch: ActivationBatch | None,
    *,
    hook_name: str,
    context: DistributedContext,
    src: int = 0,
    device: torch.device | None = None,
) -> ActivationBatch:
    """Broadcast one activation batch from ``src`` to every rank.

    Parameters
    ----------
    batch
        The batch, on the source rank. Ignored (and may be ``None``) elsewhere.
    hook_name
        Hook name, known to every rank in advance so it need not be sent.
    context
        The distributed context.
    src
        Rank holding the batch.
    device
        Device receiving ranks allocate on. Defaults to the context device.

    Returns
    -------
    ActivationBatch
        The same batch on every rank.

    Raises
    ------
    DistributedError
        If the source rank passed no batch, or the tensor cannot be encoded.
    """
    if not context.is_distributed:
        if batch is None:
            raise DistributedError("broadcast_batch called with no batch in a single-rank run")
        return batch

    # Collectives run on the backend's device; the result is then moved to the
    # device the consumers actually train on (identical for NCCL on CUDA).
    transport = context.collective_device()
    target = torch.device(device) if device is not None else context.device()
    is_src = context.rank == src
    if is_src and batch is None:
        raise DistributedError(f"rank {src} must supply a batch to broadcast")

    header = torch.zeros(_HEADER_LEN, dtype=torch.int64, device=transport)
    if is_src:
        header.copy_(torch.tensor(_encode_header(batch), dtype=torch.int64, device=transport))  # type: ignore[arg-type]
    dist.broadcast(header, src=src)

    fields = header.tolist()
    uid = int(fields[0])
    ndim = int(fields[1])
    shape = tuple(int(s) for s in fields[2 : 2 + ndim])
    dtype = _DTYPES[int(fields[2 + _MAX_DIMS])]
    flag_start = 3 + _MAX_DIMS
    flags = [bool(f) for f in fields[flag_start : flag_start + len(_PROVENANCE)]]
    spatial_raw = fields[flag_start + len(_PROVENANCE) :]
    spatial = (int(spatial_raw[0]), int(spatial_raw[1])) if spatial_raw[0] else None

    values = (
        batch.values.to(transport)  # type: ignore[union-attr]
        if is_src
        else torch.empty(shape, dtype=dtype, device=transport)
    )
    dist.broadcast(values, src=src)
    values = values.to(target) if target != transport else values

    provenance: dict[str, Tensor | None] = {}
    for name, present in zip(_PROVENANCE, flags, strict=True):
        if not present:
            provenance[name] = None
            continue
        local = getattr(batch, name) if is_src else None
        meta = torch.zeros(1 + _MAX_DIMS + 1, dtype=torch.int64, device=transport)
        if is_src:
            local_shape = list(local.shape) + [0] * (_MAX_DIMS - local.ndim)  # type: ignore[union-attr]
            meta.copy_(
                torch.tensor(
                    [local.ndim, *local_shape, _DTYPES.index(local.dtype)],  # type: ignore[union-attr]
                    dtype=torch.int64,
                    device=transport,
                )
            )
        dist.broadcast(meta, src=src)
        info = meta.tolist()
        p_ndim = int(info[0])
        p_shape = tuple(int(s) for s in info[1 : 1 + p_ndim])
        p_dtype = _DTYPES[int(info[1 + _MAX_DIMS])]
        tensor = (
            local.to(transport)  # type: ignore[union-attr]
            if is_src
            else torch.empty(p_shape, dtype=p_dtype, device=transport)
        )
        dist.broadcast(tensor, src=src)
        provenance[name] = tensor.to(target) if target != transport else tensor

    return ActivationBatch(
        values=values,
        hook_name=hook_name,
        uid=uid,
        spatial_shape=spatial,
        **provenance,  # type: ignore[arg-type]
    )


class BroadcastProducer:
    """Wrap a producer so every rank receives the producing rank's activations.

    On the producing rank this drives the wrapped :class:`ActivationProducer`;
    elsewhere it drives only the receiving side of the collectives. Because
    both sides step in lockstep, every rank iterates the identical sequence of
    uids -- which is exactly what makes the sharded delivery ledger meaningful.

    Parameters
    ----------
    producer
        The underlying producer. Required on producing ranks; may be ``None``
        elsewhere.
    hook_names
        Hook names, in a fixed order agreed by every rank.
    context
        The distributed context.
    src
        The producing rank.
    device
        Device receiving ranks allocate on.
    max_steps
        Stop after this many steps. Every rank must pass the same value.
    """

    def __init__(
        self,
        producer: ActivationProducer | None,
        *,
        hook_names: tuple[str, ...],
        context: DistributedContext,
        src: int = 0,
        device: torch.device | None = None,
        max_steps: int | None = None,
    ) -> None:
        self.producer = producer
        self.hook_names = tuple(hook_names)
        self.context = context
        self.src = src
        self.device = device
        self.max_steps = max_steps
        if context.rank == src and producer is None:
            raise DistributedError(
                f"rank {src} is the producer but was given no ActivationProducer"
            )

    @property
    def is_source(self) -> bool:
        """Whether this rank runs the backbone."""
        return self.context.rank == self.src

    def __iter__(self) -> Iterator[tuple[int, dict[str, ActivationBatch]]]:
        """Yield ``(uid, batches)`` in lockstep on every rank."""
        source = iter(self.producer) if self.is_source and self.producer is not None else None
        step = 0
        while True:
            if self.max_steps is not None and step >= self.max_steps:
                self._signal(stop=True)
                return

            local: dict[str, ActivationBatch] | None = None
            stop = False
            if source is not None:
                try:
                    _uid, local = next(source)
                except StopIteration:
                    stop = True
            stop = self._signal(stop=stop)
            if stop:
                return

            out: dict[str, ActivationBatch] = {}
            for name in self.hook_names:
                out[name] = broadcast_batch(
                    local[name] if local is not None else None,
                    hook_name=name,
                    context=self.context,
                    src=self.src,
                    device=self.device,
                )
            step += 1
            yield out[self.hook_names[0]].uid, out

    def _signal(self, *, stop: bool) -> bool:
        """Agree across ranks on whether the stream has ended."""
        if not self.context.is_distributed:
            return stop
        flag = torch.tensor([int(stop)], dtype=torch.int64, device=self.context.collective_device())
        dist.broadcast(flag, src=self.src)
        return bool(flag.item())

    def state_dict(self) -> dict[str, object]:
        """Return the wrapped producer's state, or an empty dict off-source."""
        return self.producer.state_dict() if self.producer is not None else {}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore the wrapped producer's state, if this rank has one."""
        if self.producer is not None and state:
            self.producer.load_state_dict(state)
