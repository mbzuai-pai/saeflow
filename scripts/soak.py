"""Long-run stability check.

Multi-hour SAE training fails in ways short tests never see: a buffer that
retains a little more each epoch, a queue that never quite drains, a delivery
ledger that develops a gap after the first wrap-around. This harness runs for a
wall-clock duration and watches for exactly those.

    python scripts/soak.py --minutes 10
    python scripts/soak.py --minutes 240 --mode async --consumers 4 --checkpoint-every 5000

Exit status is non-zero if any check fails, so it can be wired into a cluster
job or CI without parsing the output.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

import saeflow as sf

PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


@dataclass
class Sample:
    """One periodic observation during the soak."""

    step: int
    seconds: float
    tensor_mib: float
    rss_mib: float
    rows: int
    loss: float


@dataclass
class SoakReport:
    """The outcome of a soak run."""

    steps: int = 0
    rows: int = 0
    seconds: float = 0.0
    samples: list[Sample] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    resumes: int = 0

    @property
    def ok(self) -> bool:
        """Whether every check passed."""
        return not self.failures

    @property
    def rows_per_second(self) -> float:
        """Mean activation throughput."""
        return self.rows / self.seconds if self.seconds > 0 else 0.0

    def _slope_per_hour(self, values: list[float]) -> float:
        """Least-squares slope against wall time over the second half.

        The first half is dominated by evaluation reservoirs filling to
        capacity and by allocator warm-up -- both bounded, neither a leak -- and
        including them would swamp the signal this check exists to find.
        """
        half = len(self.samples) // 2
        xs = [s.seconds for s in self.samples[half:]]
        ys = values[half:]
        if len(xs) < 3:
            return 0.0
        n = len(xs)
        mean_x, mean_y = sum(xs) / n, sum(ys) / n
        denominator = sum((x - mean_x) ** 2 for x in xs)
        if denominator <= 0:
            return 0.0
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denominator
        return slope * 3600.0

    def tensor_growth_mib_per_hour(self) -> float:
        """Trend in live tensor storage. This is the leak detector."""
        return self._slope_per_hour([s.tensor_mib for s in self.samples])

    def rss_growth_mib_per_hour(self) -> float:
        """Trend in process RSS, reported for information only."""
        return self._slope_per_hour([s.rss_mib for s in self.samples])

    def summary(self) -> str:
        """Return a human-readable report."""
        lines = [
            f"soak: {self.steps:,} steps, {self.rows:,} rows, {self.seconds / 60:.1f} min "
            f"({self.rows_per_second:,.0f} rows/s), {self.resumes} resume(s)"
        ]
        if self.samples:
            first, last = self.samples[0], self.samples[-1]
            lines.append(
                f"  tensors {first.tensor_mib:.0f} -> {last.tensor_mib:.0f} MiB "
                f"(trend {self.tensor_growth_mib_per_hour():+.1f} MiB/h)"
            )
            lines.append(
                f"  RSS     {first.rss_mib:.0f} -> {last.rss_mib:.0f} MiB "
                f"(trend {self.rss_growth_mib_per_hour():+.1f} MiB/h, informational)"
            )
        else:
            lines.append("  no samples")
        lines.extend(f"  FAIL {failure}" for failure in self.failures)
        if self.ok:
            lines.append("  PASS all checks")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, object]:
        """Return the report as JSON-serialisable data."""
        return {
            "steps": self.steps,
            "rows": self.rows,
            "seconds": self.seconds,
            "rows_per_second": self.rows_per_second,
            "resumes": self.resumes,
            "tensor_growth_mib_per_hour": self.tensor_growth_mib_per_hour(),
            "rss_growth_mib_per_hour": self.rss_growth_mib_per_hour(),
            "failures": self.failures,
            "samples": [vars(s) for s in self.samples],
        }


def tensor_storage_mib() -> float:
    """Return the total bytes held by live tensor storages, in MiB.

    This -- not RSS -- is what detects a leak. Process RSS on CPU also reflects
    allocator behaviour: with the asynchronous runtime the backbone allocates
    activations on the producer thread and the trainer frees them on the
    consumer thread, and cross-thread frees are not promptly returned to the
    OS. RSS therefore climbs and plateaus even when the library retains
    nothing, while live tensor storage stays flat.

    Storages are keyed by address, so views and shared storages count once.
    """
    gc.collect()
    storages: dict[int, int] = {}
    for obj in gc.get_objects():
        if isinstance(obj, torch.Tensor):
            try:
                storage = obj.untyped_storage()
            except (RuntimeError, NotImplementedError):  # pragma: no cover - exotic tensors
                continue
            storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values()) / 2**20


def rss_mib() -> float:
    """Return this process's *current* resident set size in MiB.

    ``resource.getrusage`` reports only the high-water mark, which never falls
    and so cannot distinguish a leak from one early spike. Read the live value:
    ``/proc/self/statm`` on Linux, ``ps`` on macOS, peak as a last resort.
    """
    if sys.platform.startswith("linux"):
        statm = Path("/proc/self/statm").read_text().split()
        return int(statm[1]) * PAGE_SIZE / 2**20
    try:
        completed = subprocess.run(
            ["/bin/ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return int(completed.stdout.strip()) / 1024
    except (OSError, ValueError, subprocess.SubprocessError):  # pragma: no cover
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def build(
    consumers: int, d_model: int, device: str
) -> tuple[sf.GenericBackbone, list[sf.SAETrainer]]:
    """Build a backbone and ``consumers`` trainers for the soak."""
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model)
    )
    backbone = sf.GenericBackbone(model, [sf.HookPoint(name="hidden", module="1")], device=device)
    trainers = [
        sf.SAETrainer(
            f"sae{i}",
            "hidden",
            sf.TopKSAE(2 * d_model, 8 * d_model, k=16 + 16 * i, device=device),
            batch_size=1024,
            buffer_capacity=4096,
            lr=3e-4,
            device=device,
            # Exercise the paths that allocate: evaluation, statistics, resampling.
            evaluators=[{"name": "metrics", "every": 500}],
            resample_dead_every=2000,
            log_every=200,
        )
        for i in range(consumers)
    ]
    return backbone, trainers


def main(argv: list[str] | None = None) -> int:
    """Run the soak and report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=10.0, help="wall-clock duration")
    parser.add_argument("--mode", choices=("sync", "async"), default="async")
    parser.add_argument("--consumers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--data-batch", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-every", type=int, default=200, help="steps between samples")
    parser.add_argument(
        "--checkpoint-every", type=int, default=0, help="steps between checkpoint+resume cycles"
    )
    parser.add_argument(
        "--max-growth-mib-per-hour",
        type=float,
        default=32.0,
        help="fail if live tensor storage trends upward faster than this",
    )
    parser.add_argument("--output", type=Path, default=None, help="write the report as JSON")
    args = parser.parse_args(argv)

    sf.configure_logging()
    backbone, trainers = build(args.consumers, args.d_model, args.device)
    generator = torch.Generator().manual_seed(1)
    data = torch.randn(4096, args.seq_len, args.d_model, generator=generator)
    source = sf.TensorDataSource(data, batch_size=args.data_batch, shuffle=True, infinite=True)

    producer = sf.ActivationProducer(backbone, source, device=args.device)
    router = sf.ActivationRouter(trainers, hook_names=["hidden"])
    runtime = sf.build_runtime(producer, router, mode=args.mode, queue_depth=2)

    report = SoakReport()
    deadline = time.perf_counter() + args.minutes * 60
    start = time.perf_counter()
    checkpoints: dict[str, dict] = {}

    for result in runtime.stream():
        report.steps += 1
        report.rows += result.rows

        if report.steps % args.sample_every == 0:
            elapsed = time.perf_counter() - start
            loss = float(trainers[0].last_metrics.get("loss", float("nan")))
            sample = Sample(
                report.steps, elapsed, tensor_storage_mib(), rss_mib(), report.rows, loss
            )
            report.samples.append(sample)
            if math.isnan(loss) or math.isinf(loss):
                report.failures.append(f"loss became {loss} at step {report.steps}")
                break
            print(
                f"  step {report.steps:>8,}  {elapsed / 60:>6.1f} min  "
                f"tensors {sample.tensor_mib:>7.0f} MiB  RSS {sample.rss_mib:>7.0f} MiB  "
                f"{report.rows / elapsed:>10,.0f} rows/s  loss {loss:.4f}",
                flush=True,
            )

        # Round-trip trainer state periodically: the resume path allocates, and
        # a leak there only shows up over many cycles.
        if args.checkpoint_every and report.steps % args.checkpoint_every == 0:
            for trainer in trainers:
                checkpoints[trainer.name] = trainer.state_dict()
            for trainer in trainers:
                trainer.load_state_dict(checkpoints[trainer.name])
            report.resumes += 1

        if time.perf_counter() >= deadline:
            break

    report.seconds = time.perf_counter() - start
    # Breaking out of stream() leaves batches in the async queue. Those are
    # routed on the way out rather than discarded, so the ledger legitimately
    # counts a few more deliveries than this loop saw yielded; runtime.stats is
    # the authoritative count of what was routed.
    report.steps = runtime.stats.steps
    report.rows = runtime.stats.rows

    ledger = runtime.router.ledger
    if not ledger.is_clean:
        report.failures.append(
            f"delivery ledger: {ledger.duplicates} duplicate(s), {ledger.gaps} gap(s)"
        )
    for name, record in ledger.totals().items():
        if record.delivered != report.steps:
            report.failures.append(
                f"{name} received {record.delivered} batches, producer emitted {report.steps}"
            )
    growth = report.tensor_growth_mib_per_hour()
    if growth > args.max_growth_mib_per_hour:
        report.failures.append(
            f"live tensor storage trending +{growth:.1f} MiB/h, above the "
            f"{args.max_growth_mib_per_hour} MiB/h limit"
        )

    print(report.summary())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report.as_dict(), indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
