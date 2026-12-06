"""The SAEFlow benchmark suite.

Covers the contract from the design document: activation throughput, SAE
training throughput, routing overhead, peak memory, backbone utilisation, and
multi-consumer scaling.

    python -m benchmarks.run --suite smoke
    python -m benchmarks.run --suite full --device cuda --output results/a100.json
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

import saeflow as sf
from benchmarks.common import BenchmarkResult, build_backbone, measure, save_results, system_info

# Each configuration needs to run long enough to reach steady accelerator
# clocks. A two-second measurement reports boost-ramp behaviour, not
# throughput, and it does so unevenly -- the cheapest configuration finishes
# before the clocks arrive, which is how a scaling curve ends up claiming that
# adding a consumer speeds production up.
SUITES: dict[str, dict[str, Sequence]] = {
    "smoke": {"consumers": (1, 2), "d_model": (256,), "depth": (2,), "steps": (20,)},
    # A small backbone: one autoencoder already costs more than the forward
    # pass, so sharing it saves little. This is the pessimistic end of the
    # curve, and it is worth measuring precisely because it bounds the claim.
    "full": {"consumers": (1, 2, 4, 8), "d_model": (768,), "depth": (6,), "steps": (500,)},
    # A backbone shaped like a real language model, where the forward pass
    # dominates. This is the regime streaming is designed for, and where
    # sharing one pass across many autoencoders actually pays.
    "heavy": {"consumers": (1, 2, 4, 8), "d_model": (2048,), "depth": (24,), "steps": (120,)},
}


def _source(d_model: int, batch_size: int, seq_len: int) -> sf.TensorDataSource:
    generator = torch.Generator().manual_seed(0)
    data = torch.randn(batch_size * 64, seq_len, d_model, generator=generator)
    return sf.TensorDataSource(data, batch_size=batch_size, shuffle=False, infinite=True)


def _trainers(count: int, d_model: int, device: str, batch_size: int) -> list[sf.SAETrainer]:
    torch.manual_seed(0)
    return [
        sf.SAETrainer(
            f"sae{i}",
            "resid",
            sf.TopKSAE(d_model, d_model * 8, k=32, device=device),
            batch_size=batch_size,
            buffer_capacity=batch_size,
            shuffle_buffer=False,
            holdout=False,
            device=device,
        )
        for i in range(count)
    ]


def benchmark_fanout(
    *,
    consumers: int,
    d_model: int,
    depth: int,
    steps: int,
    device: str,
    mode: str,
    batch_size: int = 8,
    seq_len: int = 128,
    sae_batch: int = 1024,
    warmup_steps: int = 30,
) -> BenchmarkResult:
    """Measure one backbone feeding ``consumers`` autoencoders."""
    backbone = build_backbone(d_model=d_model, depth=depth, device=device)
    trainers = _trainers(consumers, d_model, device, sae_batch)
    # Built once, outside the timed region: generating it is a fixed ~200 MB
    # allocation that would otherwise be charged to whichever configuration ran
    # it, penalising the fastest ones most and skewing every scaling ratio.
    source = _source(d_model, batch_size, seq_len)
    warmup_source = _source(d_model, batch_size, seq_len)
    warmup_trainers = _trainers(consumers, d_model, device, sae_batch)

    def run() -> tuple[int, int]:
        producer = sf.ActivationProducer(backbone, source, device=device, max_steps=steps)
        router = sf.ActivationRouter(trainers, hook_names=["resid"], copy_mode="share")
        stats = sf.build_runtime(producer, router, mode=mode, queue_depth=2).run()
        trained = sum(t.state.rows_trained for t in trainers)
        return stats.rows, trained

    def warmup() -> None:
        producer = sf.ActivationProducer(
            backbone, warmup_source, device=device, max_steps=warmup_steps
        )
        router = sf.ActivationRouter(warmup_trainers, hook_names=["resid"], copy_mode="share")
        sf.build_runtime(producer, router, mode=mode).run()

    return measure(
        run,
        name="fanout",
        params={
            "consumers": consumers,
            "d_model": d_model,
            "depth": depth,
            "steps": steps,
            "mode": mode,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "sae_batch": sae_batch,
        },
        warmup=warmup,
        device=device,
    )


def benchmark_routing_overhead(
    *, consumers: int, d_model: int, depth: int, steps: int, device: str
) -> BenchmarkResult:
    """Measure the router's own cost, with consumers that do no work."""
    backbone = build_backbone(d_model=d_model, depth=depth, device=device)
    collectors = [
        sf.CollectingConsumer(f"c{i}", ["resid"], store_values=False) for i in range(consumers)
    ]

    source = _source(d_model, 8, 128)

    def run() -> tuple[int, int]:
        producer = sf.ActivationProducer(backbone, source, device=device, max_steps=steps)
        router = sf.ActivationRouter(collectors, hook_names=["resid"], copy_mode="share")
        stats = sf.build_runtime(producer, router, mode="sync").run()
        return stats.rows, 0

    return measure(
        run,
        name="routing_overhead",
        params={"consumers": consumers, "d_model": d_model, "depth": depth, "steps": steps},
        device=device,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark suite."""
    parser = argparse.ArgumentParser(description="SAEFlow benchmarks")
    parser.add_argument("--suite", choices=sorted(SUITES), default="smoke")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=("sync", "async"), default="sync")
    parser.add_argument("--output", default=None, help="write results to this JSON file")
    args = parser.parse_args(argv)

    suite = SUITES[args.suite]
    sf.configure_logging()
    print(f"system: {system_info()}")

    # Warm the whole stack before the first measurement. Accelerator clocks
    # ramp and kernels are selected on first use, and without this the first
    # configuration measured absorbs all of it -- which is exactly the
    # single-consumer baseline every scaling ratio is divided by.
    print("warming up...", flush=True)
    benchmark_fanout(
        consumers=max(suite["consumers"]),
        d_model=max(suite["d_model"]),
        depth=max(suite["depth"]),
        steps=max(30, min(suite["steps"]) // 4),
        device=args.device,
        mode=args.mode,
    )

    results: list[BenchmarkResult] = []
    for d_model in suite["d_model"]:
        for depth in suite["depth"]:
            for steps in suite["steps"]:
                for consumers in suite["consumers"]:
                    result = benchmark_fanout(
                        consumers=consumers,
                        d_model=d_model,
                        depth=depth,
                        steps=steps,
                        device=args.device,
                        mode=args.mode,
                    )
                    results.append(result)
                    print(
                        f"fanout consumers={consumers:2d} d_model={d_model} "
                        f"{result.rows_per_second:>12,.0f} rows/s produced  "
                        f"{result.trained_rows_per_second:>12,.0f} rows/s trained"
                    )
                results.append(
                    benchmark_routing_overhead(
                        consumers=max(suite["consumers"]),
                        d_model=d_model,
                        depth=depth,
                        steps=steps,
                        device=args.device,
                    )
                )

    baseline = next((r for r in results if r.params.get("consumers") == 1), None)
    if baseline is not None:
        print("\nmulti-consumer scaling (trained rows/s relative to 1 consumer):")
        for result in results:
            if result.name != "fanout":
                continue
            ratio = result.trained_rows_per_second / max(baseline.trained_rows_per_second, 1e-9)
            print(f"  {result.params['consumers']:2d} consumers: {ratio:5.2f}x")

    if args.output:
        print(f"\nwrote {save_results(results, args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
