"""Losses, schedules, buffers, and feature statistics."""

from __future__ import annotations

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import ConfigError
from saeflow.training.buffer import ActivationBuffer
from saeflow.training.loss import (
    AuxiliaryTopKLoss,
    LossContext,
    ReconstructionLoss,
    SparsityPenalty,
    build_loss,
    default_loss_for,
)
from saeflow.training.optim import build_optimizer
from saeflow.training.schedule import build_schedule

# -- schedules -----------------------------------------------------------------


def test_warmup_cosine_shape():
    schedule = sf.WarmupCosineSchedule(1.0, total_steps=100, warmup_steps=10)
    assert schedule(0) == pytest.approx(0.0)
    assert schedule(10) == pytest.approx(1.0)
    assert schedule(100) == pytest.approx(0.0, abs=1e-9)
    assert schedule(1000) == pytest.approx(0.0, abs=1e-9)


def test_schedules_are_pure_functions_of_step():
    schedule = sf.WarmupCosineSchedule(1.0, total_steps=50, warmup_steps=5)
    forward = [schedule(i) for i in range(50)]
    backward = [schedule(i) for i in reversed(range(50))][::-1]
    assert forward == backward


def test_build_schedule_from_scalar_and_mapping():
    assert build_schedule(3e-4)(10) == pytest.approx(3e-4)
    assert build_schedule({"name": "linear", "start": 0, "end": 1, "steps": 4})(2) == 0.5


def test_schedule_rejects_zero_steps():
    with pytest.raises(ConfigError, match="steps must be"):
        sf.training.LinearSchedule(0, 1, steps=0)


# -- losses --------------------------------------------------------------------


def test_reconstruction_kinds_agree_on_a_perfect_fit():
    sae = sf.VanillaSAE(4, 8)
    x = torch.randn(6, 4)
    out = sf.SAEOutput(reconstruction=x.clone(), features=torch.zeros(6, 8))
    for kind in ("mse", "sum_mse", "normalized_mse"):
        value = ReconstructionLoss(kind)(x, out, LossContext(sae=sae)).total
        assert float(value) == pytest.approx(0.0, abs=1e-12)


def test_unknown_reconstruction_kind():
    with pytest.raises(ConfigError, match="unknown reconstruction loss"):
        ReconstructionLoss("l1")


def test_sparsity_coefficient_follows_its_schedule():
    penalty = SparsityPenalty({"name": "linear", "start": 0.0, "end": 5.0, "steps": 100})
    assert penalty.coefficient_at(0) == 0.0
    assert penalty.coefficient_at(50) == pytest.approx(2.5)
    assert penalty.coefficient_at(200) == 5.0


def test_sparsity_scales_by_decoder_norm():
    sae = sf.VanillaSAE(4, 8, normalize_decoder=False)
    sae.W_dec.data.fill_(0.0)
    sae.W_dec.data[0] = 1.0
    out = sf.SAEOutput(reconstruction=torch.zeros(2, 4), features=torch.ones(2, 8))
    value = SparsityPenalty(1.0)(torch.zeros(2, 4), out, LossContext(sae=sae)).total
    assert float(value.detach()) == pytest.approx(2.0)  # only two unit-norm decoder rows contribute


def test_auxk_is_inert_without_dead_features():
    sae = sf.TopKSAE(4, 16, k=2)
    x = torch.randn(8, 4)
    result = AuxiliaryTopKLoss()(x, sae(x), LossContext(sae=sae, dead_features=None))
    assert float(result.total) == 0.0


def test_auxk_activates_dead_features():
    sae = sf.TopKSAE(4, 16, k=2)
    x = torch.randn(8, 4)
    dead = torch.zeros(16, dtype=torch.bool)
    dead[8:] = True
    result = AuxiliaryTopKLoss()(x, sae(x), LossContext(sae=sae, dead_features=dead))
    assert float(result.total.detach()) > 0.0
    assert result.metrics["dead_features"] == 8.0


def test_default_loss_picks_auxk_for_topk():
    topk = default_loss_for(sf.TopKSAE(4, 16, k=2))
    relu = default_loss_for(sf.VanillaSAE(4, 16))
    assert any(isinstance(t, AuxiliaryTopKLoss) for t in topk.terms)
    assert any(isinstance(t, SparsityPenalty) for t in relu.terms)


def test_composite_loss_sums_terms():
    sae = sf.VanillaSAE(4, 8)
    x = torch.randn(6, 4)
    out = sae(x)
    loss = build_loss([{"name": "reconstruction"}, {"name": "sparsity", "coefficient": 1.0}])
    result = loss(x, out, LossContext(sae=sae))
    assert set(result.terms) == {"sum_mse", "sparsity"}
    total = sum(float(v.detach()) for v in result.terms.values())
    assert float(result.total.detach()) == pytest.approx(total)


# -- optimizer -----------------------------------------------------------------


def test_build_optimizer_by_name_and_mapping():
    sae = sf.VanillaSAE(4, 8)
    assert isinstance(build_optimizer(sae, "adamw", lr=1e-3), torch.optim.AdamW)
    built = build_optimizer(sae, {"name": "sgd", "momentum": 0.9}, lr=0.1)
    assert isinstance(built, torch.optim.SGD)


def test_build_optimizer_rejects_unknown_name():
    with pytest.raises(ConfigError, match="unknown optimizer"):
        build_optimizer(sf.VanillaSAE(4, 8), "lion")


# -- buffer --------------------------------------------------------------------


@pytest.mark.parametrize("chunking", [[48], [16, 16, 16], [1, 3, 5, 7, 11, 21], [24, 24]])
def test_buffer_output_is_invariant_to_arrival_chunking(chunking):
    rows = torch.arange(96.0).reshape(48, 2)

    def run(sizes):
        buffer = ActivationBuffer(batch_size=4, capacity=16, shuffle=True, seed=7)
        emitted, offset = [], 0
        for size in sizes:
            buffer.extend(rows[offset : offset + size])
            offset += size
            emitted.extend(t.clone() for t in buffer.drain())
        return emitted

    reference = run([48])
    candidate = run(chunking)
    assert len(reference) == len(candidate) == 12
    assert all(torch.equal(a, b) for a, b in zip(reference, candidate, strict=True))


def test_buffer_without_shuffle_preserves_order():
    buffer = ActivationBuffer(batch_size=2, shuffle=False)
    buffer.extend(torch.arange(8.0).reshape(4, 2))
    assert [b.flatten().tolist() for b in buffer.drain()] == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_buffer_flush_returns_the_remainder():
    buffer = ActivationBuffer(batch_size=4, shuffle=False)
    buffer.extend(torch.arange(12.0).reshape(6, 2))
    list(buffer.drain())
    assert buffer.flush().shape == (2, 2)
    assert buffer.pending == 0


def test_buffer_state_round_trip_preserves_pending_rows():
    a = ActivationBuffer(batch_size=4, capacity=8, shuffle=True, seed=1)
    a.extend(torch.arange(20.0).reshape(10, 2))
    list(a.drain())
    b = ActivationBuffer(batch_size=4, capacity=8, shuffle=True, seed=1)
    b.load_state_dict(a.state_dict())
    assert b.pending == a.pending
    a.extend(torch.arange(100.0, 112.0).reshape(6, 2))
    b.extend(torch.arange(100.0, 112.0).reshape(6, 2))
    assert all(torch.equal(x, y) for x, y in zip(a.drain(), b.drain(), strict=True))


def test_buffer_rejects_bad_shapes():
    with pytest.raises(ConfigError, match="2-D row matrix"):
        ActivationBuffer(4).extend(torch.zeros(4, 4, 4))


def test_buffer_capacity_rounds_up_to_whole_microbatches():
    assert ActivationBuffer(batch_size=4, capacity=10).capacity == 12


# -- feature statistics --------------------------------------------------------


def test_statistics_track_firing_rate_and_magnitude():
    stats = sf.FeatureStatistics(4)
    stats.update(torch.tensor([[1.0, 0.0, 2.0, 0.0], [3.0, 0.0, 0.0, 0.0]]), step=0)
    assert stats.firing_rate().tolist() == [1.0, 0.0, 0.5, 0.0]
    assert stats.mean_activation()[0] == pytest.approx(2.0)
    assert stats.activation_variance()[0] == pytest.approx(1.0)


def test_dead_mask_uses_the_inactivity_window():
    stats = sf.FeatureStatistics(4)
    stats.update(torch.tensor([[1.0, 0.0, 2.0, 0.0]]), step=0)
    stats.update(torch.tensor([[5.0, 0.0, 0.0, 0.0]]), step=10)
    # Feature 0 fired at step 10; feature 2 at step 0; 1 and 3 never fired.
    assert stats.dead_mask(step=12, window=5).tolist() == [False, True, True, True]
    assert stats.dead_mask(step=12, window=20).tolist() == [False] * 4
    assert stats.dead_fraction(step=12, window=5) == pytest.approx(0.75)


def test_never_fired_features_die_once_the_window_elapses():
    stats = sf.FeatureStatistics(2)
    stats.update(torch.tensor([[1.0, 0.0]]), step=0)
    assert stats.dead_mask(step=5, window=10).tolist() == [False, False]
    assert stats.dead_mask(step=11, window=10).tolist() == [True, True]


def test_statistics_summary_keys():
    stats = sf.FeatureStatistics(4)
    stats.update(torch.eye(4), step=0)
    summary = stats.summary(step=1, window=10)
    assert "features/dead_fraction" in summary
    assert summary["features/rows_seen"] == 4.0


def test_statistics_reset():
    stats = sf.FeatureStatistics(4)
    stats.update(torch.eye(4), step=0)
    stats.reset()
    assert int(stats.num_rows) == 0
    assert stats.last_active_step.tolist() == [-1] * 4


def test_statistics_reduced_is_identity_without_distribution():
    stats = sf.FeatureStatistics(4)
    assert stats.reduced() is stats


def test_statistics_accumulate_in_the_widest_dtype_the_device_supports():
    from saeflow.training.stats import accumulator_dtype

    assert accumulator_dtype(None) is torch.float64
    assert accumulator_dtype("cpu") is torch.float64
    # MPS has no float64 and raises rather than downcasting, which would make
    # every Apple-silicon GPU run fail at trainer construction.
    assert accumulator_dtype("mps") is torch.float32


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
def test_statistics_work_on_mps():
    stats = sf.FeatureStatistics(8, device="mps")
    stats.update(torch.eye(8, device="mps"), step=0)
    assert stats.firing_rate().sum() > 0
