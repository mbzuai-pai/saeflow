"""Backbone adapters."""

from __future__ import annotations

import pytest
import torch
from tests._helpers.models import ToyCausalLM, ToyDiT, ToyMLP

import saeflow as sf
from saeflow._internal.errors import ConfigError, HookError
from saeflow.backbone.dit import find_block_stack
from saeflow.backbone.language import find_layer_stack


def test_generic_backbone_accepts_tensor_mapping_and_tuple():
    model = ToyMLP()
    backbone = sf.GenericBackbone(model, [sf.HookPoint(name="hidden", module="1")])
    for payload in (torch.zeros(2, 16), {"inputs": torch.zeros(2, 16)}, (torch.zeros(2, 16),)):
        assert backbone(payload)["hidden"].values.shape == (2, 32)


def test_generic_backbone_keeps_provenance():
    backbone = sf.GenericBackbone(ToyMLP(), [sf.HookPoint(name="hidden", module="1")])
    out = backbone({"inputs": torch.zeros(3, 16), "sample_ids": torch.arange(3)})
    assert out["hidden"].sample_ids.tolist() == [0, 1, 2]


def test_backbone_is_frozen_by_default():
    backbone = sf.GenericBackbone(ToyMLP(), [sf.HookPoint(name="hidden", module="1")])
    assert not backbone.model.training
    assert all(not p.requires_grad for p in backbone.model.parameters())
    assert not backbone({"inputs": torch.zeros(1, 16)})["hidden"].values.requires_grad


def test_probe_reports_widths():
    backbone = sf.GenericBackbone(ToyMLP(), [sf.HookPoint(name="hidden", module="1")])
    assert backbone.probe(torch.zeros(1, 16)) == {"hidden": 32}


def test_d_model_before_a_forward_pass_is_an_error():
    backbone = sf.GenericBackbone(ToyMLP(), [sf.HookPoint(name="hidden", module="1")])
    with pytest.raises(ConfigError, match="is unknown"):
        backbone.d_model("hidden")


def test_layer_stack_autodetection():
    assert find_layer_stack(ToyCausalLM()) == "model.layers"
    assert find_block_stack(ToyDiT()) == "transformer_blocks"


def test_layer_stack_failure_is_actionable():
    with pytest.raises(HookError, match="pass explicit HookPoint"):
        find_layer_stack(ToyMLP())


def test_causal_lm_taps_named_layers():
    backbone = sf.CausalLMBackbone(ToyCausalLM(), layers=[1, -1])
    assert backbone.hook_names == ("resid_post_1", "resid_post_3")
    out = backbone(
        {
            "input_ids": torch.randint(0, 64, (2, 7)),
            "attention_mask": torch.ones(2, 7, dtype=torch.long),
        }
    )
    assert out["resid_post_1"].values.shape == (2, 7, 16)
    assert out["resid_post_1"].attention_mask.shape == (2, 7)


def test_causal_lm_rejects_out_of_range_layers():
    with pytest.raises(ConfigError, match="out of range"):
        sf.CausalLMBackbone(ToyCausalLM(), layers=[99])


def test_causal_lm_requires_exactly_one_hook_spec():
    with pytest.raises(ConfigError, match="exactly one"):
        sf.CausalLMBackbone(ToyCausalLM())


def test_causal_lm_accepts_a_bare_tensor():
    backbone = sf.CausalLMBackbone(ToyCausalLM(), layers=[0])
    assert backbone(torch.randint(0, 64, (2, 5)))["resid_post_0"].values.shape == (2, 5, 16)


def test_dit_records_timesteps_and_grid():
    backbone = sf.DiTBackbone(ToyDiT(), blocks=[0, -1], patch_size=1, seed=3)
    out = backbone({"latents": torch.randn(2, 4, 8, 8), "sample_ids": torch.arange(2)})
    batch = out["block_0"]
    assert batch.values.shape == (2, 64, 16)
    assert batch.timesteps.shape == (2,)
    assert batch.spatial_shape == (8, 8)
    assert batch.token_ids is None


def test_dit_timesteps_are_reproducible():
    latents = torch.randn(2, 4, 8, 8)
    a = sf.DiTBackbone(ToyDiT(), blocks=[0], seed=7)
    b = sf.DiTBackbone(ToyDiT(), blocks=[0], seed=7)
    first = a({"latents": latents})["block_0"].timesteps
    second = b({"latents": latents})["block_0"].timesteps
    assert torch.equal(first, second)


def test_dit_state_carries_sampler_rng():
    backbone = sf.DiTBackbone(ToyDiT(), blocks=[0], seed=1)
    latents = torch.randn(2, 4, 8, 8)
    state = backbone.state_dict()
    expected = backbone({"latents": latents})["block_0"].timesteps
    backbone.load_state_dict(state)
    assert torch.equal(backbone({"latents": latents})["block_0"].timesteps, expected)


def test_dit_accepts_externally_supplied_timesteps():
    backbone = sf.DiTBackbone(ToyDiT(), blocks=[0])
    fixed = torch.tensor([10, 20])
    out = backbone({"latents": torch.randn(2, 4, 4, 4), "timesteps": fixed})
    assert out["block_0"].timesteps.tolist() == [10, 20]


@pytest.mark.parametrize("name", ["uniform", "logit_normal"])
def test_timestep_samplers_stay_in_range(name):
    sampler = sf.backbone.build_timestep_sampler(name, num_train_timesteps=1000, seed=0)
    steps = sampler.sample(256)
    assert int(steps.min()) >= 0
    assert int(steps.max()) < 1000


def test_timestep_sampler_state_round_trip():
    sampler = sf.UniformTimestepSampler(1000, seed=0)
    state = sampler.state_dict()
    expected = sampler.sample(5)
    sampler.load_state_dict(state)
    assert torch.equal(sampler.sample(5), expected)


def test_custom_timestep_sampler_validates_output():
    sampler = sf.CustomTimestepSampler(lambda n, g: torch.zeros(n + 1))
    with pytest.raises(ConfigError, match="must return a tensor"):
        sampler.sample(4)


def test_causal_lm_handles_layers_that_return_a_bare_tensor():
    # transformers 4.x layers return (hidden, ...); 5.x returns the tensor. The
    # auto-generated hooks specify index=0, which must not break against 5.x.
    from tests._helpers.models import ToyCausalLMTensorLayers

    backbone = sf.CausalLMBackbone(ToyCausalLMTensorLayers(), layers=[0, 2])
    out = backbone(
        {
            "input_ids": torch.randint(0, 64, (2, 6)),
            "attention_mask": torch.ones(2, 6, dtype=torch.long),
        }
    )
    assert out["resid_post_0"].values.shape == (2, 6, 16)
    assert out["resid_post_2"].attention_mask.shape == (2, 6)
