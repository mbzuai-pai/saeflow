"""The diffusion path against a real `diffusers` transformer.

Every other DiT test uses a toy module shaped like one. That checks the adapter
against our idea of a DiT, which is exactly the assumption worth doubting: the
real class names its block stack differently, takes conditioning arguments the
toy does not, and returns hidden states through a path the toy does not model.
"""

from __future__ import annotations

import pytest
import torch

import saeflow as sf

diffusers = pytest.importorskip("diffusers", reason="needs the 'diffusers' extra")

pytestmark = pytest.mark.slow

LATENT, PATCH, CHANNELS, WIDTH = 16, 2, 4, 64


@pytest.fixture(scope="module")
def transformer():
    return diffusers.DiTTransformer2DModel(
        num_attention_heads=4,
        attention_head_dim=WIDTH // 4,
        in_channels=CHANNELS,
        out_channels=CHANNELS,
        num_layers=6,
        sample_size=LATENT,
        patch_size=PATCH,
        num_embeds_ada_norm=1000,
    )


def _batch(n: int = 2) -> dict[str, torch.Tensor]:
    return {
        "latents": torch.randn(n, CHANNELS, LATENT, LATENT),
        "class_labels": torch.zeros(n, dtype=torch.long),
    }


def test_the_block_stack_is_found_on_the_real_class(transformer):
    assert sf.find_block_stack(transformer) == "transformer_blocks"


def test_capture_records_the_patch_grid_and_the_timestep(transformer):
    backbone = sf.DiTBackbone(transformer, blocks=[2, 4], patch_size=PATCH, seed=0, device="cpu")
    assert backbone.hook_names == ("block_2", "block_4")

    captured = backbone.forward(_batch())
    for batch in captured.values():
        # (batch, patches, width); 16/2 = 8 patches a side.
        assert batch.values.shape == (2, (LATENT // PATCH) ** 2, WIDTH)
        assert batch.spatial_shape == (LATENT // PATCH, LATENT // PATCH)
        # A timestep per sample, so downstream analysis can condition on it.
        assert batch.timesteps is not None
        assert batch.timesteps.shape == (2,)


def test_the_timestep_draw_is_reproducible_and_does_not_touch_global_rng(transformer):
    torch.manual_seed(0)
    before = torch.randn(4)

    first = sf.DiTBackbone(transformer, blocks=[2], patch_size=PATCH, seed=7, device="cpu")
    second = sf.DiTBackbone(transformer, blocks=[2], patch_size=PATCH, seed=7, device="cpu")
    a = first.forward(_batch())["block_2"].timesteps
    b = second.forward(_batch())["block_2"].timesteps
    assert a is not None and b is not None
    assert torch.equal(a, b)

    torch.manual_seed(0)
    assert torch.equal(torch.randn(4), before), "the timestep draw perturbed the global RNG"


def test_autoencoders_train_on_a_real_diffusion_transformer(tmp_path, transformer):
    backbone = sf.DiTBackbone(transformer, blocks=[2, 4], patch_size=PATCH, seed=0, device="cpu")
    source = sf.TensorDataSource(
        {
            "latents": torch.randn(64, CHANNELS, LATENT, LATENT),
            "class_labels": torch.zeros(64, dtype=torch.long),
        },
        batch_size=4,
        shuffle=False,
        infinite=True,
    )
    trainers = [
        sf.SAETrainer(
            f"sae_{hook}",
            hook,
            sf.TopKSAE(WIDTH, WIDTH * 4, k=8),
            batch_size=128,
            buffer_capacity=128,
            shuffle_buffer=False,
        )
        for hook in backbone.hook_names
    ]
    with sf.Experiment(
        backbone=backbone, source=source, trainers=trainers, run_dir=tmp_path, log_every=1000
    ) as run:
        summary = run.fit(max_steps=12)

    assert summary.metrics["router/duplicates"] == 0
    assert summary.metrics["router/gaps"] == 0
    for name, steps in summary.trainer_steps.items():
        assert steps > 0, f"{name} took no optimizer step"
