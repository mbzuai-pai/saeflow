"""Invariant: a distributed checkpoint contains every autoencoder, in both modes.

This is the coverage gap that let a real defect through. Every other distributed
test hand-builds producers and routers; none of them went through
:class:`~saeflow.Experiment` and :class:`~saeflow.CheckpointManager`. That pair
is where the two objects disagree about what "shared" means.

In ``replicated`` mode every rank holds an identical copy of every trainer, so
one rank writing them all is right. In ``sharded`` mode the trainers are
partitioned and rank 0 -- the one that runs the backbone -- typically owns none
of them, so "rank 0 writes the trainers" writes nothing at all. The run logs a
successful checkpoint, and the resume starts from random weights.
"""

from __future__ import annotations

import json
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
BATCH = 4
STEPS = 12


def _experiment(
    rank: int,
    ctx: sf.DistributedContext,
    mode: str,
    run_dir: Path,
    runtime_mode: str = "sync",
    checkpoint_every: int = 0,
) -> sf.Experiment:
    names = [f"sae{i}" for i in range(4)]
    plan = sf.plan_placement(names, context=ctx, mode=mode)
    torch.manual_seed(17)
    trainers = [
        sf.SAETrainer(
            name,
            "hidden",
            sf.TopKSAE(D_HIDDEN, 64, k=4),
            batch_size=BATCH,
            buffer_capacity=BATCH,
            shuffle_buffer=False,
            lr=2e-3,
            distributed=ctx if plan.replicas(name) > 1 else None,
        )
        for name in names
    ]
    backbone = source = None
    if plan.produces(rank):
        backbone = sf.GenericBackbone(
            ElementwiseNet(D_IN, D_HIDDEN, seed=0),
            [sf.HookPoint(name="hidden", module="expand")],
            device="cpu",
        )
        data = torch.randn(4096, D_IN, generator=torch.Generator().manual_seed(11))
        source = sf.ShardedDataSource(
            sf.TensorDataSource(data, batch_size=BATCH, shuffle=False, infinite=True),
            rank=rank,
            world_size=ctx.world_size,
        )
    config = sf.RunConfig(
        name="roundtrip",
        output_dir=str(run_dir),
        backbone=sf.BackboneConfig(
            type="generic", hook_points=[{"name": "hidden", "module": "expand"}], device="cpu"
        ),
        data=sf.DataConfig(type="random", batch_size=BATCH, kwargs={"num_samples": 4096}),
        runtime=sf.RuntimeConfig(mode=runtime_mode, device="cpu"),
        saes=[],
        logging=sf.LoggingConfig(console_every=0, jsonl=False),
        checkpoint=sf.CheckpointConfig(every=checkpoint_every, save_at_end=True),
    )
    return sf.Experiment(
        backbone=backbone,
        source=source,
        trainers=trainers,
        config=config,
        distributed=ctx,
        placement=plan,
        run_dir=run_dir,
        checkpoint=sf.CheckpointManager(run_dir / "checkpoints", distributed=ctx),
        log_every=1000,
    )


def checkpoint_worker(rank: int, world_size: int, tmp_path: Path, mode: str) -> None:
    """Train, checkpoint, then rebuild from scratch and resume into it."""
    ctx = sf.DistributedContext.from_env(backend="gloo", timeout_seconds=90)
    try:
        run_dir = tmp_path / mode
        experiment = _experiment(rank, ctx, mode, run_dir)
        experiment.fit(STEPS)
        trained = {t.name: t.sae.state_dict()["W_enc"].clone() for t in experiment.trainers}

        resumed = _experiment(rank, ctx, mode, run_dir)
        payload = resumed.checkpoints.load()
        for trainer in resumed.trainers:
            if trainer.name not in payload.trainers:
                raise AssertionError(
                    f"rank {rank} owns {trainer.name} but the checkpoint has "
                    f"only {sorted(payload.trainers)}"
                )
            trainer.load_state_dict(payload.trainers[trainer.name])
        for name, weight in trained.items():
            restored = next(t for t in resumed.trainers if t.name == name)
            if not torch.equal(restored.sae.state_dict()["W_enc"], weight):
                raise AssertionError(f"rank {rank}: {name} did not round-trip")
    finally:
        ctx.shutdown()


@pytest.mark.parametrize("mode", ["replicated", "sharded"])
def test_every_autoencoder_survives_a_distributed_checkpoint(tmp_path, mode):
    spawn(checkpoint_worker, 3, str(tmp_path), mode)

    latest = sorted((tmp_path / mode / "checkpoints").glob("step_*"))[-1]
    meta = json.loads((latest / "meta.json").read_text())
    assert meta["trainers"] == [f"sae{i}" for i in range(4)], (
        f"{mode}: meta.json lists {meta['trainers']}"
    )

    stored = set()
    for path in sorted(latest.glob("rank*.pt")):
        stored |= set(torch.load(path, map_location="cpu", weights_only=False)["trainers"])
    assert stored == {f"sae{i}" for i in range(4)}, f"{mode}: checkpoint holds {sorted(stored)}"


def test_replicated_stores_one_copy_of_each_autoencoder(tmp_path):
    """Writing trainers per rank must not multiply a replicated checkpoint by W."""
    spawn(checkpoint_worker, 3, str(tmp_path), "replicated")

    latest = sorted((tmp_path / "replicated" / "checkpoints").glob("step_*"))[-1]
    copies: dict[str, int] = {}
    for path in sorted(latest.glob("rank*.pt")):
        for name in torch.load(path, map_location="cpu", weights_only=False)["trainers"]:
            copies[name] = copies.get(name, 0) + 1
    assert set(copies.values()) == {1}, f"trainer state duplicated across ranks: {copies}"


def runtime_mode_worker(rank: int, world_size: int, tmp_path: Path, runtime_mode: str) -> None:
    """Run sharded placement under the given runtime mode, checkpointing mid-run.

    Checkpointing matters here: CheckpointManager barriers three times, and a
    barrier issued from the training loop while the producer thread is mid
    broadcast is the interleaving that wedges the job.
    """
    ctx = sf.DistributedContext.from_env(backend="gloo", timeout_seconds=60)
    try:
        experiment = _experiment(
            rank, ctx, "sharded", tmp_path / runtime_mode, runtime_mode, checkpoint_every=4
        )
        summary = experiment.fit(STEPS)
        if summary.steps < STEPS:
            raise AssertionError(f"rank {rank} ran {summary.steps} of {STEPS} steps")
    finally:
        ctx.shutdown()


@pytest.mark.parametrize("runtime_mode", ["sync", "async"])
def test_sharded_placement_runs_under_both_runtimes(tmp_path, runtime_mode):
    """Sharded placement is the only shape with collectives on two threads.

    The activation broadcast runs on the producer thread while the training loop
    runs on the main one. A coordination reduction sharing the default process
    group can therefore interleave with that broadcast differently on different
    ranks, and the job wedges with every GPU pinned at 100% and no output at all.

    Nothing covered sharded *and* async together, so the deadlock reached a
    24-GPU cluster run before anything noticed.
    """
    spawn(runtime_mode_worker, 3, str(tmp_path), runtime_mode, timeout=120)


def close_worker(rank: int, world_size: int, tmp_path: Path) -> None:
    """Close an experiment and confirm the process group is gone."""
    import torch.distributed as dist

    ctx = sf.DistributedContext.from_env(backend="gloo", timeout_seconds=60)
    experiment = _experiment(rank, ctx, "replicated", tmp_path / "close")
    experiment.fit(4)
    experiment.close()
    if dist.is_initialized():
        raise AssertionError(f"rank {rank}: close() left the process group alive")


def test_close_releases_the_process_group(tmp_path):
    """``close()`` documents that it releases distributed resources.

    It only flushed the logger, so every distributed run exited with torch's
    warning that ``destroy_process_group()`` was never called -- visible at the
    end of each of the cluster logs.
    """
    spawn(close_worker, 2, str(tmp_path), timeout=120)


class _TwoTap(torch.nn.Module):
    """A model with two tappable layers, so hooks can be split across ranks."""

    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.Linear(D_IN, D_HIDDEN)
        self.second = torch.nn.Linear(D_HIDDEN, D_HIDDEN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.second(torch.relu(self.first(x)))


def two_hook_worker(rank: int, world_size: int, tmp_path: Path) -> None:
    """Sharded placement where each rank's autoencoders cover only one hook."""
    ctx = sf.DistributedContext.from_env(backend="gloo", timeout_seconds=60)
    try:
        names = ["a_h1", "b_h2", "c_h1"]
        hooks = {"a_h1": "h1", "b_h2": "h2", "c_h1": "h1"}
        plan = sf.plan_placement(names, context=ctx, mode="sharded")
        torch.manual_seed(3)
        trainers = [
            sf.SAETrainer(
                name,
                hooks[name],
                sf.TopKSAE(D_HIDDEN, 64, k=4),
                batch_size=BATCH,
                buffer_capacity=BATCH,
                shuffle_buffer=False,
            )
            for name in names
        ]
        backbone = source = None
        if plan.produces(rank):
            backbone = sf.GenericBackbone(
                _TwoTap(),
                [sf.HookPoint(name="h1", module="first"), sf.HookPoint(name="h2", module="second")],
                device="cpu",
            )
            source = sf.TensorDataSource(
                torch.randn(2048, D_IN), batch_size=BATCH, shuffle=False, infinite=True
            )
        experiment = sf.Experiment(
            backbone=backbone,
            source=source,
            trainers=trainers,
            distributed=ctx,
            placement=plan,
            run_dir=tmp_path / "two-hook",
            log_every=10_000,
        )
        summary = experiment.fit(STEPS)
        if summary.steps < STEPS:
            raise AssertionError(f"rank {rank} ran {summary.steps} of {STEPS}")
    finally:
        ctx.shutdown()


def test_sharded_ranks_agree_on_the_hook_list(tmp_path):
    """Every rank must broadcast the same number of tensors, in the same order.

    ``BroadcastProducer`` sends one tensor per entry in ``hook_names``. A rank
    that lists only the hooks its *own* autoencoders subscribe to expects the
    wrong count, and the job wedges inside the collective before it can log a
    single step -- eight GPUs pinned at 100% with nothing in the log but the
    placement line.

    Every other distributed test uses a single hook, so the lists agreed by
    accident and the mismatch could not arise. This one splits two hooks across
    the ranks, which is the ordinary shape for "many autoencoders, one backbone".
    """
    spawn(two_hook_worker, 3, str(tmp_path), timeout=120)
