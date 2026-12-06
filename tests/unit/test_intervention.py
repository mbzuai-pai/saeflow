"""Activation intervention and the downstream loss-recovered metric."""

from __future__ import annotations

import pytest
import torch
from tests._helpers.models import ToyCausalLM, ToyCausalLMWithHead, ToyMLP

import saeflow as sf
from saeflow._internal.errors import ConfigError
from saeflow.activation.hooks import extract_tensor, inject_tensor
from saeflow.activation.transform import RunningStandardize
from saeflow.evaluation.downstream import LossRecoveredEvaluator, causal_lm_cross_entropy

# -- intervention --------------------------------------------------------------


def test_zero_ablation_removes_the_signal():
    model = ToyMLP()
    manager = sf.InterventionManager(model, [sf.HookPoint(name="mid", module="1")])
    x = torch.randn(3, 16)
    with manager.apply({"mid": sf.zero_ablate}):
        out = model(x)
    assert torch.allclose(out, model[2].bias.expand_as(out))


def test_identity_intervention_is_exact():
    model = ToyMLP()
    manager = sf.InterventionManager(model, [sf.HookPoint(name="mid", module="1")])
    x = torch.randn(3, 16)
    baseline = model(x)
    with manager.apply({"mid": lambda a: a}):
        assert torch.allclose(model(x), baseline)


def test_mean_ablation_preserves_scale():
    activation = torch.randn(8, 4) * 5 + 3
    ablated = sf.mean_ablate(activation)
    assert ablated.shape == activation.shape
    assert torch.allclose(ablated.mean(0), activation.mean(0), atol=1e-6)
    assert float(ablated.std(0).max()) < 1e-6  # no input-dependent variation left


def test_hooks_are_removed_after_the_block():
    model = ToyMLP()
    manager = sf.InterventionManager(model, [sf.HookPoint(name="mid", module="1")])
    with manager.apply({"mid": sf.zero_ablate}):
        pass
    assert not model[1]._forward_hooks
    assert torch.allclose(model(torch.ones(1, 16)), model(torch.ones(1, 16)))


def test_intervention_on_a_tuple_payload_keeps_the_shape():
    # transformers 4.x layers return (hidden, ...); the payload must go back as
    # a tuple or the next layer breaks.
    model = ToyCausalLM()
    manager = sf.InterventionManager(model, [sf.HookPoint(name="l0", module="model.layers.0")])
    ids = torch.randint(0, 64, (2, 5))
    with manager.apply({"l0": sf.zero_ablate}):
        out = model(input_ids=ids)
    assert out.shape == (2, 5, 16)


def test_unknown_hook_is_rejected():
    manager = sf.InterventionManager(ToyMLP(), [sf.HookPoint(name="mid", module="1")])
    with pytest.raises(ConfigError, match="unknown hook"), manager.apply({"nope": sf.zero_ablate}):
        pass


def test_inject_is_the_inverse_of_extract():
    hook = sf.HookPoint(name="h", module="0", index=0)
    payload = (torch.zeros(2, 3), "metadata")
    replacement = torch.ones(2, 3)
    rebuilt = inject_tensor(payload, hook, replacement)
    assert isinstance(rebuilt, tuple) and rebuilt[1] == "metadata"
    assert torch.equal(extract_tensor(rebuilt, hook), replacement)


# -- invertible value transforms -----------------------------------------------


@pytest.mark.parametrize(
    "transform",
    [
        sf.Identity(),
        sf.Flatten(),
        sf.ScaleToUnitNorm(),
        RunningStandardize(8),
        sf.Compose([sf.ScaleToUnitNorm(), sf.CastDType("float32")]),
    ],
)
def test_value_transforms_round_trip(transform):
    transform.train()
    x = torch.randn(64, 8) * 5 + 2
    transform(sf.ActivationBatch(values=x, hook_name="h"))  # prime running statistics
    transform.eval()
    assert torch.allclose(transform.invert_values(transform.apply_values(x)), x, atol=1e-4)


# -- loss recovered ------------------------------------------------------------


def _identity_sae(d_model: int) -> sf.TopKSAE:
    """An autoencoder that reconstructs its input exactly."""
    sae = sf.TopKSAE(d_model, d_model, k=d_model, post_activation="identity")
    with torch.no_grad():
        sae.W_enc.copy_(torch.eye(d_model))
        sae.W_dec.copy_(torch.eye(d_model))
        sae.b_enc.zero_()
        sae.b_dec.zero_()
    return sae


def _context(sae, backbone, transform=None) -> sf.EvalContext:
    return sf.EvalContext(
        sae=sae, step=0, hook_name="resid_post_1", backbone=backbone, transform=transform
    )


def _batches(n: int = 2):
    torch.manual_seed(0)
    return [{"input_ids": torch.randint(0, 64, (2, 6))} for _ in range(n)]


def test_a_perfect_reconstruction_recovers_all_of_the_loss():
    backbone = sf.CausalLMBackbone(ToyCausalLMWithHead(), layers=[1])
    evaluator = LossRecoveredEvaluator(_batches(), every=1)
    result = evaluator.evaluate(_context(_identity_sae(16), backbone))
    assert result["loss_recovered"] == pytest.approx(1.0, abs=1e-4)
    assert result["loss_reconstructed"] == pytest.approx(result["loss_clean"], abs=1e-5)
    assert result["loss_delta"] == pytest.approx(0.0, abs=1e-5)


def test_a_destroyed_reconstruction_scores_far_from_perfect():
    # A zero reconstruction damages the model. Which side of the mean-ablation
    # baseline it lands on depends on the model, so assert the unambiguous
    # thing: the spliced loss is clearly worse than clean, and the recovered
    # fraction is nowhere near 1.
    backbone = sf.CausalLMBackbone(ToyCausalLMWithHead(), layers=[1])
    sae = _identity_sae(16)
    with torch.no_grad():
        sae.W_dec.zero_()
    result = LossRecoveredEvaluator(_batches(), every=1).evaluate(_context(sae, backbone))
    # An untrained model can even improve when a layer is deleted, so assert on
    # magnitude rather than direction: the reconstruction changed behaviour, and
    # the recovered fraction is nowhere near 1.
    assert abs(result["loss_delta"]) > 0.1
    assert abs(result["loss_recovered"] - 1.0) > 0.2


def test_recovered_is_undefined_when_ablation_costs_nothing():
    # A layer whose ablation does no damage has no behaviour to recover; the
    # ratio would be noise over noise, so it is reported as NaN rather than a
    # number someone might plot.
    backbone = sf.CausalLMBackbone(ToyCausalLMWithHead(), layers=[1])
    evaluator = LossRecoveredEvaluator(_batches(), baseline=lambda a: a, every=1)
    result = evaluator.evaluate(_context(_identity_sae(16), backbone))
    assert result["loss_recovered"] != result["loss_recovered"]  # NaN


def test_scaling_transform_is_undone_before_splicing():
    # If invert_values were skipped the reconstruction would be spliced at the
    # transform's scale and the score would collapse.
    backbone = sf.CausalLMBackbone(ToyCausalLMWithHead(), layers=[1])
    transform = sf.ScaleToUnitNorm()
    transform.train()
    transform(sf.ActivationBatch(values=torch.randn(64, 16) * 7, hook_name="h"))
    transform.eval()
    assert abs(float(transform.scale) - 1.0) > 0.05, "scale should be non-trivial"

    result = LossRecoveredEvaluator(_batches(), every=1).evaluate(
        _context(_identity_sae(16), backbone, transform)
    )
    assert result["loss_recovered"] == pytest.approx(1.0, abs=1e-3)


def test_evaluator_declares_its_backbone_requirement():
    evaluator = LossRecoveredEvaluator(_batches())
    assert evaluator.requires_backbone
    reports = sf.EvaluationSuite([evaluator]).run(
        sf.EvalContext(sae=sf.TopKSAE(8, 16, k=2), step=1), final=True
    )
    assert not reports[0].ok
    assert "requires a backbone" in reports[0].error


def test_empty_batches_are_rejected():
    with pytest.raises(ConfigError, match="at least one input batch"):
        LossRecoveredEvaluator([])


def test_cross_entropy_rejects_an_unusable_output():
    with pytest.raises(ConfigError, match="expected logits"):
        causal_lm_cross_entropy(object(), {"input_ids": torch.zeros(1, 2, dtype=torch.long)})
