"""Add a research metric of your own to a training run.

    python examples/03_custom_evaluator.py

Shows the two things a custom evaluator gets for free: scheduling, and the
guarantee that a bug in it cannot corrupt the run.
"""

from __future__ import annotations

import torch
from torch import nn

import saeflow as sf


@sf.evaluator(every=100)
def feature_entropy(ctx: sf.EvalContext) -> dict[str, float]:
    """Entropy of the feature firing distribution, in bits.

    A healthy dictionary spreads its usage: entropy near ``log2(d_sae)`` means
    every feature carries some load, while a collapsed dictionary concentrates
    firing in a handful of features and scores far lower.
    """
    if ctx.stats is None:
        return {}
    rate = ctx.stats.firing_rate()
    probs = rate / rate.sum().clamp_min(1e-12)
    entropy = -(probs * probs.clamp_min(1e-12).log2()).sum()
    return {"bits": float(entropy), "max_bits": float(torch.tensor(ctx.sae.d_sae).log2())}


@sf.evaluator(every=100)
def deliberately_broken(ctx: sf.EvalContext) -> dict[str, float]:
    """A failing evaluator, to show that it does not take the run down."""
    raise RuntimeError("this evaluator is broken on purpose")


def main() -> None:
    sf.configure_logging()
    sf.seed_everything(0)

    model = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 32))
    backbone = sf.GenericBackbone(model, [sf.HookPoint(name="hidden", module="1")])
    source = sf.TensorDataSource(torch.randn(8192, 32), batch_size=32, infinite=True)

    trainer = sf.SAETrainer(
        "sae",
        "hidden",
        sf.TopKSAE(128, 512, k=16),
        batch_size=256,
        evaluators=[feature_entropy, deliberately_broken, {"name": "metrics", "every": 100}],
    )

    with sf.Experiment(backbone=backbone, source=source, trainers=[trainer]) as run:
        summary = run.fit(max_steps=300)

    print(summary.summary())
    for report in summary.reports["sae"]:
        status = "ok" if report.ok else f"FAILED: {report.error}"
        print(f"  {report.name}: {status} {report.metrics}")
    print("\nTraining completed despite the broken evaluator.")


if __name__ == "__main__":
    main()
