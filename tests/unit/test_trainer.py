"""SAETrainer behaviour."""

from __future__ import annotations

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import ConfigError, ShapeError


def batch(uid: int = 0, *, rows: int = 4, seq: int = 8, width: int = 32) -> sf.ActivationBatch:
    return sf.ActivationBatch(values=torch.randn(rows, seq, width), hook_name="hidden", uid=uid)


def test_trainer_consumes_and_steps(make_trainer):
    trainer = make_trainer(batch_size=16, buffer_capacity=32)
    trainer.consume(batch(0))
    assert trainer.step == 2  # 32 rows / batch 16
    assert trainer.state.rows_trained == 32


def test_trainer_loss_decreases_on_repeated_data(make_trainer):
    trainer = make_trainer(batch_size=32, buffer_capacity=32, lr=3e-3, shuffle_buffer=False)
    fixed = torch.randn(4, 8, 32)
    losses = []
    for uid in range(30):
        trainer.consume(sf.ActivationBatch(values=fixed, hook_name="hidden", uid=uid))
        losses.append(trainer.last_metrics["loss"])
    assert losses[-1] < losses[0] * 0.9


def test_metrics_are_namespaced(make_trainer):
    trainer = make_trainer("mysae", batch_size=16, buffer_capacity=16)
    trainer.consume(batch(0))
    assert all(k.startswith("mysae/") for k in trainer.metrics())


def test_width_mismatch_is_caught_at_stream_start(make_trainer):
    trainer = make_trainer(d_model=32)
    info = sf.StreamInfo(hook_names=("hidden",), d_model={"hidden": 64}, device=torch.device("cpu"))
    with pytest.raises(ConfigError, match="produces width 64"):
        trainer.on_stream_start(info)


def test_width_mismatch_is_caught_at_consume(make_trainer):
    trainer = make_trainer(d_model=32)
    with pytest.raises(ShapeError, match="transform produced width"):
        trainer.consume(sf.ActivationBatch(values=torch.randn(2, 8, 16), hook_name="hidden"))


def test_lr_schedule_is_applied(make_trainer):
    trainer = make_trainer(
        batch_size=8,
        buffer_capacity=8,
        lr=1e-3,
        lr_schedule={"name": "linear", "start": 0.0, "end": 1e-3, "steps": 4},
    )
    trainer.consume(batch(0, rows=1, seq=8))
    assert trainer.last_metrics["lr"] == pytest.approx(0.0)
    trainer.consume(batch(1, rows=4, seq=8))
    assert trainer.last_metrics["lr"] > 0.0


def test_decoder_stays_unit_norm_during_training(make_trainer):
    trainer = make_trainer(batch_size=16, buffer_capacity=16, lr=1e-2)
    for uid in range(5):
        trainer.consume(batch(uid))
    norms = trainer.sae.decoder_norms()
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_gradient_clipping_is_reported(make_trainer):
    trainer = make_trainer(batch_size=16, buffer_capacity=16, grad_clip=0.5)
    trainer.consume(batch(0))
    assert trainer.last_metrics["grad_norm"] > 0.0


def test_dead_feature_resampling_runs(make_trainer):
    trainer = make_trainer(
        d_sae=64,
        k=2,
        batch_size=8,
        buffer_capacity=8,
        dead_feature_window=1,
        resample_dead_every=2,
    )
    for uid in range(6):
        trainer.consume(batch(uid, rows=1, seq=8))
    assert trainer.last_metrics.get("resampled_features", 0) > 0


def test_state_round_trip_is_exact(make_trainer):
    a = make_trainer(batch_size=16, buffer_capacity=16, seed=3)
    for uid in range(4):
        a.consume(batch(uid))
    b = make_trainer(batch_size=16, buffer_capacity=16, seed=99)
    b.load_state_dict(a.state_dict())
    assert b.step == a.step
    assert torch.equal(b.sae.W_dec, a.sae.W_dec)
    assert int(b.stats.num_rows) == int(a.stats.num_rows)


def test_state_load_rejects_a_different_architecture(make_trainer):
    a = make_trainer(d_sae=64)
    b = make_trainer(d_sae=128)
    with pytest.raises(ConfigError, match="does not match"):
        b.load_state_dict(a.state_dict())


def test_transform_is_applied_before_buffering():
    trainer = sf.SAETrainer(
        "t",
        "hidden",
        sf.TopKSAE(32, 64, k=4),
        batch_size=8,
        buffer_capacity=8,
        transform=[{"name": "select_valid_tokens", "drop_first": 1}],
    )
    mask = torch.ones(2, 5, dtype=torch.long)
    trainer.consume(
        sf.ActivationBatch(values=torch.randn(2, 5, 32), hook_name="hidden", attention_mask=mask)
    )
    assert trainer.state.rows_consumed == 8  # 2 samples x (5 - 1 bos)


def test_zero_step_run_warns(make_trainer, caplog):
    trainer = make_trainer(batch_size=1024, buffer_capacity=4096)
    trainer.consume(batch(0))
    with caplog.at_level("WARNING"):
        trainer.on_stream_end()
    assert "took no optimizer steps" in caplog.text


def test_trainer_ignores_hooks_it_did_not_subscribe_to(make_trainer):
    trainer = make_trainer(hook="hidden")
    assert trainer.hook_names == ("hidden",)
