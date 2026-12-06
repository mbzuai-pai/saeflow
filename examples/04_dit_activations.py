"""Train an autoencoder on diffusion-transformer activations.

    python examples/04_dit_activations.py

Uses a toy DiT so it runs anywhere. The point is the timestep handling: which
timesteps you sample decides what the features mean, so sampling is explicit,
seeded, and recorded on every batch.
"""

from __future__ import annotations

import torch
from torch import nn

import saeflow as sf


class Block(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.nn.functional.gelu(self.linear(x))


class ToyDiT(nn.Module):
    """A patchify-transformer-unpatchify stack shaped like a real DiT."""

    def __init__(self, in_channels: int = 4, d_model: int = 128, blocks: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(in_channels, d_model)
        self.time_embed = nn.Embedding(1000, d_model)
        self.transformer_blocks = nn.ModuleList([Block(d_model) for _ in range(blocks)])

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, **_: object):
        batch, channels, height, width = hidden_states.shape
        tokens = hidden_states.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
        hidden = self.proj(tokens) + self.time_embed(timestep)[:, None, :]
        for block in self.transformer_blocks:
            hidden = block(hidden)
        return hidden


@sf.evaluator(every=50)
def timestep_coverage(ctx: sf.EvalContext) -> dict[str, float]:
    """How much of the schedule the captured activations actually covered."""
    seen = ctx.extras.get("timesteps")
    return {} if seen is None else {"min": float(min(seen)), "max": float(max(seen))}


def main() -> None:
    sf.configure_logging()
    sf.seed_everything(0)

    backbone = sf.DiTBackbone(
        ToyDiT(),
        blocks=[1, 3],
        # Rectified-flow models are trained with most weight in the middle of
        # the schedule; sampling the same way keeps features on-distribution.
        timestep_sampler={"name": "logit_normal", "mean": 0.0, "std": 1.0},
        patch_size=1,
        seed=0,
    )
    latents = torch.randn(2048, 4, 8, 8)
    source = sf.TensorDataSource({"latents": latents}, batch_size=16, infinite=True)

    trainer = sf.SAETrainer(
        "dit_sae",
        "block_3",
        sf.TopKSAE(128, 1024, k=16),
        batch_size=1024,
        evaluators=[{"name": "metrics", "every": 50}],
    )

    with sf.Experiment(backbone=backbone, source=source, trainers=[trainer]) as run:
        summary = run.fit(max_steps=200)

    print(summary.summary())
    batch = backbone({"latents": latents[:4]})["block_3"]
    print(f"timesteps sampled: {batch.timesteps.tolist()}")
    print(f"patch grid: {batch.spatial_shape}, tokens per sample: {batch.values.shape[1]}")


if __name__ == "__main__":
    main()
