"""Train two sparse autoencoders on one toy backbone.

    python examples/01_quickstart.py

Runs on CPU in a few seconds. The point is the shape of the API, not the
science: one backbone forward feeds every autoencoder.
"""

from __future__ import annotations

import torch
from torch import nn

import saeflow as sf


def main() -> None:
    sf.configure_logging()
    sf.seed_everything(0)

    model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 64))
    backbone = sf.GenericBackbone(model, [sf.HookPoint(name="hidden", module="1")])
    source = sf.TensorDataSource(torch.randn(16_384, 64), batch_size=64, infinite=True)

    trainers = [
        sf.SAETrainer(
            f"topk{k}",
            "hidden",
            sf.TopKSAE(256, 1024, k=k),
            batch_size=512,
            lr=3e-4,
            evaluators=[{"name": "metrics", "every": 100}],
        )
        for k in (8, 32)
    ]

    with sf.Experiment(backbone=backbone, source=source, trainers=trainers) as run:
        summary = run.fit(max_steps=400)

    print(summary.summary())
    for trainer in trainers:
        metrics = trainer.metrics()
        print(
            f"{trainer.name}: "
            f"L0={metrics[f'{trainer.name}/l0']:.1f}  "
            f"EV={metrics.get(f'{trainer.name}/metrics/explained_variance', float('nan')):.3f}"
        )


if __name__ == "__main__":
    main()
