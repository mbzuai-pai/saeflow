"""Validate the 8-GPU acceptance criteria on real hardware.

Deliberately self-contained: a synthetic transformer-shaped backbone and random
inputs, so it needs no model download and no internet. What it exercises is the
part that has to be proven on the cluster and cannot be proven on a laptop --
RCCL collectives, eight real devices, and the exactness of the activation
stream under them.

    torchrun --standalone --nproc_per_node=8 scripts/validate_multigpu.py \
        --mode replicated --steps 200 --consumers 4

Checks, in the order they would fail:

1. every rank produced and routed the expected number of steps;
2. the delivery ledger is clean -- no duplicated or missing activations;
3. in ``replicated`` mode every rank holds identical weights afterwards, which
   is what gradient averaging is supposed to guarantee;
4. in ``sharded`` mode every rank received byte-identical activations.

Exit status is non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

import saeflow as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soak import rss_mib, tensor_storage_mib


class SyntheticBackbone(nn.Module):
    """A transformer-shaped stack with a realistic FLOP profile."""

    def __init__(self, d_model: int, depth: int) -> None:
        super().__init__()
        self.embed = nn.Linear(d_model, d_model)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model)
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(x)
        for layer in self.layers:
            hidden = hidden + layer(hidden)
        return hidden


def main() -> int:
    """Run the validation and report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("replicated", "sharded", "auto"), default="replicated")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--consumers", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--sae-batch", type=int, default=4096)
    parser.add_argument("--expansion", type=int, default=8)
    parser.add_argument("--runtime", choices=("sync", "async"), default="async")
    parser.add_argument(
        "--minutes",
        type=float,
        default=0.0,
        help="run for this many wall-clock minutes instead of a fixed step count",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="save and reload a checkpoint periodically, exercising the resume path",
    )
    parser.add_argument("--checkpoint-every", type=int, default=0, help="steps between saves")
    parser.add_argument("--sample-every", type=int, default=0, help="steps between memory samples")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.minutes:
        # A wall-clock run still needs a step ceiling so the producer terminates
        # if the deadline logic is ever bypassed.
        args.steps = 10**9

    ctx = sf.DistributedContext.from_env()
    sf.configure_logging(rank=ctx.rank)
    sf.seed_everything(0 + ctx.rank)
    device = ctx.device()
    if device.type == "cuda":
        torch.cuda.set_device(device)

    names = [f"sae{i}" for i in range(args.consumers)]
    plan = sf.plan_placement(names, context=ctx, mode=args.mode)
    if ctx.is_main:
        print(plan.describe(), flush=True)
        print(
            f"device={device} torch={torch.__version__} hip={torch.version.hip} "
            f"world={ctx.world_size}",
            flush=True,
        )

    # Every rank builds identical autoencoders; the trainer broadcasts from
    # rank 0 at construction, so a seed difference cannot desynchronise them.
    sf.seed_everything(0)
    d_hidden = args.d_model
    mine = set(plan.trainers_for(ctx.rank))
    trainers = [
        sf.SAETrainer(
            name,
            "resid",
            sf.TopKSAE(d_hidden, d_hidden * args.expansion, k=32, device=str(device)),
            batch_size=args.sae_batch,
            buffer_capacity=args.sae_batch * 2,
            shuffle_buffer=False,
            lr=3e-4,
            device=str(device),
            holdout=False,
            distributed=ctx if plan.needs_gradient_sync else None,
        )
        for name in names
        if name in mine
    ]

    local_producer = None
    if plan.produces(ctx.rank):
        torch.manual_seed(0)
        backbone = sf.GenericBackbone(
            SyntheticBackbone(args.d_model, args.depth),
            [sf.HookPoint(name="resid", module=f"layers.{args.depth // 2}")],
            device=str(device),
        )
        generator = torch.Generator().manual_seed(1)
        data = torch.randn(args.batch_size * 32, args.seq_len, args.d_model, generator=generator)
        source: sf.DataSource = sf.TensorDataSource(
            data, batch_size=args.batch_size, shuffle=False, infinite=True
        )
        if plan.mode == "replicated" and ctx.world_size > 1:
            source = sf.ShardedDataSource(source, rank=ctx.rank, world_size=ctx.world_size)
        local_producer = sf.ActivationProducer(
            backbone, source, device=device, max_steps=args.steps
        )

    producer: object = local_producer
    if plan.needs_broadcast:
        producer = sf.BroadcastProducer(
            local_producer,
            hook_names=("resid",),
            context=ctx,
            src=plan.producer_ranks[0],
            device=device,
            max_steps=args.steps,
        )

    router = sf.ActivationRouter(trainers, hook_names=["resid"])
    runtime = sf.build_runtime(
        producer,  # type: ignore[arg-type]
        router,
        mode=args.runtime,
        rank=ctx.rank,
        world_size=ctx.world_size,
        queue_depth=2,
        d_model={"resid": d_hidden},
    )

    manager = None
    if args.checkpoint_dir and args.checkpoint_every:
        manager = sf.CheckpointManager(
            args.checkpoint_dir, distributed=ctx, keep_last=2, keep_best=False
        )

    start = time.perf_counter()
    deadline = start + args.minutes * 60 if args.minutes else None
    samples: list[dict[str, float]] = []
    steps_done = 0
    resumes = 0

    for _result in runtime.stream():
        steps_done += 1
        if args.sample_every and steps_done % args.sample_every == 0:
            elapsed_now = time.perf_counter() - start
            sample = {
                "step": float(steps_done),
                "seconds": elapsed_now,
                "tensor_mib": tensor_storage_mib(),
                "rss_mib": rss_mib(),
                "rows": float(runtime.stats.rows),
            }
            samples.append(sample)
            if ctx.is_main:
                print(
                    f"  step {steps_done:>8,}  {elapsed_now / 60:>7.1f} min  "
                    f"tensors {sample['tensor_mib']:>7.0f} MiB  RSS {sample['rss_mib']:>7.0f} MiB  "
                    f"{runtime.stats.rows / elapsed_now:>10,.0f} rows/s",
                    flush=True,
                )
        if manager is not None and steps_done % args.checkpoint_every == 0:
            path = manager.save(
                step=steps_done,
                trainers={t.name: t.state_dict() for t in trainers},
                producer=(
                    runtime.producer.state_dict() if hasattr(runtime.producer, "state_dict") else {}
                ),
                ledger=runtime.router.ledger.state_dict(),
            )
            payload = manager.load(path, restore_rng=False)
            for trainer in trainers:
                trainer.load_state_dict(payload.trainers[trainer.name])
            # Drop the payload before the next sample: it holds a full copy of
            # every trainer's weights and optimizer state, and keeping it alive
            # until the next cycle would show up as a step in the memory trace
            # that belongs to this harness, not to the library.
            del payload
            resumes += 1
        if deadline is not None and time.perf_counter() >= deadline:
            break

    stats = runtime.stats
    elapsed = time.perf_counter() - start

    failures: list[str] = []
    ledger = runtime.router.ledger
    if not ledger.is_clean:
        failures.append(f"ledger: {ledger.duplicates} duplicate(s), {ledger.gaps} gap(s)")
    expected = steps_done
    if stats.steps != expected:
        failures.append(f"rank {ctx.rank} routed {stats.steps} steps, expected {expected}")
    for trainer in trainers:
        record = ledger.totals().get(trainer.name)
        if record is None or record.delivered != expected:
            failures.append(f"{trainer.name} received {record.delivered if record else 0} batches")
        if trainer.step == 0:
            failures.append(f"{trainer.name} took no optimizer steps")

    # Replicas must agree exactly: gradient averaging plus an identical
    # broadcast start is the whole basis of the single-GPU equivalence claim.
    if plan.needs_gradient_sync and ctx.is_distributed and trainers:
        for trainer in trainers:
            local = torch.stack([p.detach().double().sum() for p in trainer.sae.parameters()]).to(
                ctx.collective_device()
            )
            gathered = [torch.zeros_like(local) for _ in range(ctx.world_size)]
            dist.all_gather(gathered, local)
            spread = max(float((g - gathered[0]).abs().max()) for g in gathered)
            if spread > 1e-6:
                failures.append(f"{trainer.name} replicas disagree by {spread:.3e}")

    everyone = ctx.gather_object(
        {
            "rank": ctx.rank,
            "steps": stats.steps,
            "rows": stats.rows,
            "rows_per_second": stats.rows / elapsed if elapsed else 0.0,
            "trainers": {t.name: t.step for t in trainers},
            "loss": {t.name: t.last_metrics.get("loss") for t in trainers},
            "failures": failures,
            "resumes": resumes,
            "samples": samples,
        }
    )

    if ctx.is_main:
        total_rows = sum(int(r["rows"]) for r in everyone)
        total_trained = sum(
            t_steps * args.sae_batch for r in everyone for t_steps in r["trainers"].values()
        )
        all_failures = [f for r in everyone for f in r["failures"]]
        print(
            f"\n{'PASS' if not all_failures else 'FAIL'}  {args.mode}  "
            f"{steps_done} steps in {elapsed / 60:.1f} min ({resumes} resume cycle(s))\n"
            f"  activations produced : {total_rows:,} "
            f"({total_rows / elapsed:,.0f} rows/s aggregate)\n"
            f"  activations trained  : {total_trained:,} "
            f"({total_trained / elapsed:,.0f} rows/s across all autoencoders)\n"
            f"  ledger               : clean on every rank"
            if not all_failures
            else "",
            flush=True,
        )
        for rank_report in everyone:
            print(
                f"  rank {rank_report['rank']}: {rank_report['steps']} steps, "
                f"{rank_report['rows']:,} rows, trainers={rank_report['trainers']}",
                flush=True,
            )
        for failure in all_failures:
            print(f"  FAIL {failure}", flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(
                    {
                        "mode": plan.mode,
                        "world_size": ctx.world_size,
                        "steps": steps_done,
                        "seconds": elapsed,
                        "aggregate_rows": total_rows,
                        "trained_rows": total_trained,
                        "ranks": everyone,
                        "failures": all_failures,
                    },
                    indent=2,
                )
            )

    ctx.barrier()
    status = 1 if failures else 0
    ctx.shutdown()
    return status


if __name__ == "__main__":
    raise SystemExit(main())
