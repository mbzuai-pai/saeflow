"""Invariant: distributed training matches single-process training.

Both parallel modes are covered, and they make different promises:

``replicated``
    ``W`` ranks at local batch ``B`` must match one rank at batch ``W*B``.
    Gradient averaging changes the summation order, so agreement is to
    floating-point tolerance rather than bitwise.

``sharded``
    Each autoencoder lives on exactly one rank and sees the whole stream at the
    same batch size, so it must match a single-process run *bitwise*.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

import saeflow as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests._helpers.models import ElementwiseNet
from tests.distributed.conftest import spawn

pytestmark = [pytest.mark.distributed, pytest.mark.slow]

D_IN = 16
D_HIDDEN = 32
PRODUCER_BATCH = 4
STEPS = 24


def _backbone() -> sf.GenericBackbone:
    return sf.GenericBackbone(
        ElementwiseNet(D_IN, D_HIDDEN, seed=0),
        [sf.HookPoint(name="hidden", module="expand")],
        device="cpu",
    )


def _dataset() -> torch.Tensor:
    return torch.randn(4096, D_IN, generator=torch.Generator().manual_seed(11))


def _source(batch_size: int) -> sf.TensorDataSource:
    return sf.TensorDataSource(_dataset(), batch_size=batch_size, shuffle=False, infinite=True)


#: A row-separable objective. The default for TopK is not: its auxiliary term
#: divides by the batch's total reconstruction error, so each replica normalises
#: by its own shard and gradient averaging cannot undo the difference. Naming the
#: loss here makes these tests assert the equivalence that actually holds, rather
#: than passing because `dead_feature_window` kept the auxiliary term at zero.
ROW_SEPARABLE_LOSS = [
    {"name": "reconstruction", "kind": "sum_mse"},
    {"name": "auxk", "normalize": False},
]


def _trainer(
    name: str,
    *,
    batch_size: int,
    d_sae: int = 64,
    k: int = 4,
    distributed: sf.DistributedContext | None = None,
    loss: object = None,
    dead_feature_window: int = 10_000,
) -> sf.SAETrainer:
    torch.manual_seed(17)
    return sf.SAETrainer(
        name,
        "hidden",
        sf.TopKSAE(D_HIDDEN, d_sae, k=k),
        batch_size=batch_size,
        buffer_capacity=batch_size,
        shuffle_buffer=False,  # ordering must line up across ranks
        lr=2e-3,
        loss=ROW_SEPARABLE_LOSS if loss is None else loss,
        dead_feature_window=dead_feature_window,
        distributed=distributed,
    )


def _drive(trainers, source, *, steps: int) -> None:
    producer = sf.ActivationProducer(_backbone(), source, max_steps=steps)
    router = sf.ActivationRouter(trainers, hook_names=["hidden"])
    sf.build_runtime(producer, router, mode="sync").run()


# -- replicated -----------------------------------------------------------------


def replicated_worker(rank: int, world_size: int, tmp_path: Path) -> None:
    """Train one replica over this rank's data shard."""
    ctx = sf.DistributedContext.from_env(backend="gloo", timeout_seconds=90)
    try:
        assert ctx.world_size == world_size
        trainer = _trainer("sae", batch_size=PRODUCER_BATCH, distributed=ctx)
        source = sf.ShardedDataSource(_source(PRODUCER_BATCH), rank=rank, world_size=world_size)
        _drive([trainer], source, steps=STEPS)
        # global_stats() is collective: every rank has to call it, or the ranks
        # that skipped it deadlock the ones that did not.
        firing = trainer.global_stats().firing_count
        if ctx.is_main:
            torch.save(
                {"state": trainer.sae.state_dict(), "step": trainer.step, "firing": firing},
                tmp_path / "distributed.pt",
            )
    finally:
        ctx.shutdown()


@pytest.mark.parametrize("world_size", [2, 4])
def test_replicated_matches_a_single_process_with_the_larger_batch(tmp_path, world_size):
    spawn(replicated_worker, world_size, str(tmp_path))
    actual = torch.load(tmp_path / "distributed.pt", weights_only=False)

    reference = _trainer("sae", batch_size=PRODUCER_BATCH * world_size)
    _drive([reference], _source(PRODUCER_BATCH * world_size), steps=STEPS)

    assert actual["step"] == reference.step == STEPS
    for key, value in reference.sae.state_dict().items():
        torch.testing.assert_close(actual["state"][key], value, atol=2e-5, rtol=2e-4, msg=key)
    assert torch.equal(actual["firing"], reference.stats.firing_count)


# -- sharded --------------------------------------------------------------------


def sharded_worker(rank: int, world_size: int, tmp_path: Path) -> None:
    """Rank 0 runs the backbone; the other ranks each own one autoencoder."""
    ctx = sf.DistributedContext.from_env(backend="gloo", timeout_seconds=90)
    try:
        names = [f"sae{i}" for i in range(world_size - 1)]
        plan = sf.plan_placement(names, context=ctx, mode="sharded")
        mine = plan.trainers_for(rank)
        trainers = [
            _trainer(name, batch_size=PRODUCER_BATCH, d_sae=64 + 16 * names.index(name))
            for name in mine
        ]

        local = None
        if plan.produces(rank):
            local = sf.ActivationProducer(_backbone(), _source(PRODUCER_BATCH), max_steps=STEPS)
        producer = sf.BroadcastProducer(
            local,
            hook_names=("hidden",),
            context=ctx,
            src=0,
            device=torch.device("cpu"),
            max_steps=STEPS,
        )
        router = sf.ActivationRouter(trainers, hook_names=["hidden"])
        runtime = sf.build_runtime(producer, router, mode="sync", d_model={"hidden": D_HIDDEN})
        runtime.run()
        runtime.router.ledger.verify()

        for trainer in trainers:
            torch.save(
                {"state": trainer.sae.state_dict(), "step": trainer.step},
                tmp_path / f"{trainer.name}.pt",
            )
    finally:
        ctx.shutdown()


@pytest.mark.parametrize("world_size", [2, 3])
def test_sharded_matches_single_process_bitwise(tmp_path, world_size):
    spawn(sharded_worker, world_size, str(tmp_path))

    names = [f"sae{i}" for i in range(world_size - 1)]
    references = [
        _trainer(name, batch_size=PRODUCER_BATCH, d_sae=64 + 16 * i) for i, name in enumerate(names)
    ]
    _drive(references, _source(PRODUCER_BATCH), steps=STEPS)

    for reference in references:
        actual = torch.load(tmp_path / f"{reference.name}.pt", weights_only=False)
        assert actual["step"] == reference.step > 0
        for key, value in reference.sae.state_dict().items():
            assert torch.equal(actual["state"][key], value), f"{reference.name}/{key}"


# -- transport ------------------------------------------------------------------


def broadcast_worker(rank: int, world_size: int, tmp_path: Path) -> None:
    """Every rank must receive byte-identical activations and provenance."""
    ctx = sf.DistributedContext.from_env(backend="gloo", timeout_seconds=90)
    try:
        source_batch = None
        if rank == 0:
            generator = torch.Generator().manual_seed(5)
            source_batch = sf.ActivationBatch(
                values=torch.randn(3, 7, D_HIDDEN, generator=generator),
                hook_name="hidden",
                uid=42,
                sample_ids=torch.tensor([1, 2, 3]),
                attention_mask=torch.ones(3, 7, dtype=torch.long),
                spatial_shape=(2, 4),
            )
        received = sf.distributed.broadcast_batch(
            source_batch, hook_name="hidden", context=ctx, src=0, device=torch.device("cpu")
        )
        torch.save(
            {
                "values": received.values,
                "uid": received.uid,
                "sample_ids": received.sample_ids,
                "mask": received.attention_mask,
                "spatial": received.spatial_shape,
            },
            tmp_path / f"rank{rank}.pt",
        )
    finally:
        ctx.shutdown()


def test_broadcast_preserves_values_and_provenance(tmp_path):
    world_size = 3
    spawn(broadcast_worker, world_size, str(tmp_path))
    payloads = [torch.load(tmp_path / f"rank{r}.pt", weights_only=False) for r in range(world_size)]
    first = payloads[0]
    assert first["uid"] == 42
    assert first["spatial"] == (2, 4)
    assert first["values"].shape == (3, 7, D_HIDDEN)
    for other in payloads[1:]:
        assert torch.equal(other["values"], first["values"])
        assert torch.equal(other["sample_ids"], first["sample_ids"])
        assert torch.equal(other["mask"], first["mask"])
        assert other["uid"] == first["uid"]
        assert other["spatial"] == first["spatial"]
