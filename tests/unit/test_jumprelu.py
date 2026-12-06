"""JumpReLU autoencoders and the L0 penalty that goes with them."""

from __future__ import annotations

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import ConfigError
from saeflow.sae.jumprelu import jump_relu, step
from saeflow.training.loss import L0Penalty, LossContext


def test_jump_relu_gates_on_the_threshold():
    pre = torch.tensor([[-1.0, 0.05, 0.5, 2.0]])
    threshold = torch.tensor([0.1, 0.1, 0.1, 0.1])
    out = jump_relu(pre, threshold, 1e-3)
    # Survivors keep their full magnitude -- that is the point of a JumpReLU.
    assert out.tolist() == [[0.0, 0.0, 0.5, 2.0]]


def test_step_is_the_indicator():
    pre = torch.tensor([[0.05, 0.5]])
    assert step(pre, torch.tensor([0.1, 0.1]), 1e-3).tolist() == [[0.0, 1.0]]


def test_threshold_receives_gradient():
    # The indicator's true derivative is zero a.e.; without the straight-through
    # estimator the threshold could never move.
    torch.manual_seed(0)
    pre = torch.randn(256, 16)
    threshold = torch.full((16,), 0.3, requires_grad=True)
    jump_relu(pre, threshold, bandwidth=0.5).sum().backward()
    assert threshold.grad is not None
    assert bool((threshold.grad.abs() > 0).any())


def test_step_gradient_reaches_the_threshold_not_the_input():
    # The sparsity decision lives in the threshold, so that is where the L0
    # gradient must land.
    pre = torch.randn(64, 8, requires_grad=True)
    threshold = torch.full((8,), 0.2, requires_grad=True)
    step(pre, threshold, bandwidth=0.5).sum().backward()
    assert threshold.grad is not None and bool((threshold.grad.abs() > 0).any())
    assert bool((pre.grad == 0).all())


def test_wider_bandwidth_reaches_more_features():
    torch.manual_seed(0)
    pre = torch.randn(512, 32)

    def active_gradients(bandwidth: float) -> int:
        threshold = torch.full((32,), 0.3, requires_grad=True)
        jump_relu(pre, threshold, bandwidth).sum().backward()
        return int((threshold.grad.abs() > 0).sum())

    assert active_gradients(1.0) > active_gradients(1e-3)


def test_forward_shapes_and_config_round_trip(tmp_path):
    sae = sf.JumpReLUSAE(8, 32, threshold=0.05, bandwidth=0.01)
    out = sae(torch.randn(16, 8))
    assert out.reconstruction.shape == (16, 8)
    assert "threshold" in out.aux
    restored = sf.SAE.load_pretrained(sae.save_pretrained(tmp_path))
    assert isinstance(restored, sf.JumpReLUSAE)
    assert torch.allclose(restored.log_threshold, sae.log_threshold)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"threshold": 0.0}, "threshold must be positive"),
        ({"bandwidth": 0.0}, "bandwidth must be positive"),
    ],
)
def test_invalid_hyperparameters(kwargs, match):
    with pytest.raises(ConfigError, match=match):
        sf.JumpReLUSAE(8, 32, **kwargs)


def test_l0_penalty_scales_with_the_active_count():
    sae = sf.JumpReLUSAE(4, 16, threshold=0.05, bandwidth=0.01)
    x = torch.randn(32, 4)
    out = sae(x)
    result = L0Penalty(2.0)(x, out, LossContext(sae=sae))
    assert result.metrics["l0_coefficient"] == 2.0
    assert float(result.total.detach()) == pytest.approx(2.0 * result.metrics["l0_raw"], rel=1e-5)


def test_l0_penalty_falls_back_without_a_threshold():
    # Top-k enforces sparsity structurally, so L0 is a constant and contributes
    # no gradient -- but it should still report.
    sae = sf.TopKSAE(4, 16, k=3)
    x = torch.randn(8, 4)
    result = L0Penalty(1.0)(x, sae(x), LossContext(sae=sae))
    assert result.metrics["l0_raw"] == pytest.approx(3.0)


def test_training_moves_the_threshold_and_reduces_loss():
    torch.manual_seed(0)
    trainer = sf.SAETrainer(
        "jump",
        "h",
        sf.JumpReLUSAE(16, 64, threshold=0.1, bandwidth=0.5),
        loss=[{"name": "reconstruction"}, {"name": "l0", "coefficient": 0.02}],
        batch_size=64,
        buffer_capacity=64,
        shuffle_buffer=False,
        lr=3e-3,
    )
    start = trainer.sae.log_threshold.detach().clone()
    fixed = torch.randn(8, 8, 16)
    losses = []
    for uid in range(40):
        trainer.consume(sf.ActivationBatch(values=fixed, hook_name="h", uid=uid))
        losses.append(trainer.last_metrics["loss"])

    assert trainer.step == 40
    assert losses[-1] < losses[0], "reconstruction should improve"
    moved = (trainer.sae.log_threshold.detach() - start).abs()
    assert float(moved.max()) > 1e-4, "the straight-through estimator did not move any threshold"
