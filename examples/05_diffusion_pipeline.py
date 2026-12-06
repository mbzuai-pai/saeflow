"""Train autoencoders on a diffusion transformer, from generation.

    pip install "saeflow[diffusers]"
    python examples/05_diffusion_pipeline.py --steps 50

Downloads a pipeline, so it needs network access and an accelerator. Pass
``--toy`` to run the same code against a stand-in pipeline on CPU, which is what
the test suite does.

The point is what a pipeline is: not a model you call once, but a sampling loop
that calls a model repeatedly. Each tapped block therefore fires once per
denoising step, and ``reduce="concat"`` keeps all of them.
"""

from __future__ import annotations

import argparse

import torch
from torch import nn

import saeflow as sf

PROMPTS = [
    "a photo of a tabby cat on a windowsill",
    "an oil painting of a harbour at dawn",
    "a red bicycle leaning on a brick wall",
    "a bowl of ramen, steam rising",
    "a snow-covered pine forest at dusk",
    "a hot air balloon over farmland",
    "a close-up of a sunflower",
    "a city street in the rain at night",
]


class ToyPipeline:
    """A stand-in with the shape of a diffusers pipeline, and none of the weight."""

    def __init__(self, width: int = 64, depth: int = 4, tokens: int = 32) -> None:
        self.transformer = _ToyTransformer(width, depth)
        self.width, self.tokens = width, tokens

    def __call__(self, *, prompt, num_inference_steps=1, **_ignored):
        # A real pipeline encodes the prompts; this one only needs their count.
        latents = torch.randn(len(prompt), self.tokens, self.width)
        for _ in range(num_inference_steps):
            latents = self.transformer(latents)
        return latents


class _ToyTransformer(nn.Module):
    def __init__(self, width: int, depth: int) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList(_ToyBlock(width) for _ in range(depth))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.transformer_blocks:
            x = block(x)
        return x


class _ToyBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.update(x)


def build(args: argparse.Namespace):
    """Return a backbone tapping the first and last block of the denoiser."""
    if args.toy:
        return sf.backbone_for(
            ToyPipeline(),
            layers=[0, -1],
            device="cpu",
            reduce="concat",
            call_kwargs={"num_inference_steps": args.inference_steps},
        )

    from diffusers import DiffusionPipeline

    pipeline = DiffusionPipeline.from_pretrained(args.model, dtype=torch.bfloat16)
    return sf.backbone_for(
        pipeline,
        layers=[0, -1],
        device="cuda",
        reduce="concat",
        call_kwargs={
            "num_inference_steps": args.inference_steps,
            # SANA-Sprint refuses a value here unless the step count is exactly 2.
            "intermediate_timesteps": None if args.inference_steps != 2 else 1.3,
            "guidance_scale": 0.0,
            "output_type": "latent",  # skip the VAE; nothing here needs the image
            "height": args.resolution,
            "width": args.resolution,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
    )
    parser.add_argument("--steps", type=int, default=50, help="training steps")
    parser.add_argument("--inference-steps", type=int, default=1, help="denoising steps per call")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2, help="images per backbone call")
    parser.add_argument("--toy", action="store_true", help="use the CPU stand-in")
    args = parser.parse_args()

    sf.configure_logging()
    backbone = build(args)
    print(f"tapping {backbone.hook_names} on {type(backbone.pipeline).__name__}")

    every = max(args.steps // 4, 1)
    config = sf.from_mapping(
        sf.RunConfig,
        {
            "name": "diffusion-example",
            "seed": 0,
            "runtime": {"mode": "sync", "max_steps": args.steps, "device": backbone.device.type},
            "logging": {"console_every": every},
            # Name a real metric, or keep_best silently keeps nothing: metric
            # keys are namespaced by trainer.
            "checkpoint": {"every": 0, "keep_best": False, "save_at_end": False, "resume": "never"},
            "saes": [
                {
                    "name": f"topk_{hook}",
                    "hook": hook,
                    "sae": {
                        "class": "TopKSAE",
                        "expansion_factor": 4 if args.toy else 16,
                        "k": 32,
                    },
                    "batch_size": 64 if args.toy else 4096,
                    "lr": 1e-4,
                    "evaluators": [
                        {
                            "name": "metrics",
                            "every": every,
                            "metrics": ["explained_variance", "l0", "dead_feature_fraction"],
                        }
                    ],
                }
                for hook in backbone.hook_names
            ],
        },
    )
    experiment = sf.Experiment.from_config(
        config,
        model=backbone,
        data=sf.PromptSource(PROMPTS, batch_size=args.batch_size),
    )
    summary = experiment.fit()
    for name, reports in sorted(summary.reports.items()):
        last = reports[-1].metrics if reports else {}
        print(
            f"{name}: explained variance {last.get('explained_variance', float('nan')):.3f}  "
            f"L0 {last.get('l0', float('nan')):.1f}  "
            f"dead {last.get('dead_feature_fraction', float('nan')):.3f}"
        )
    experiment.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
