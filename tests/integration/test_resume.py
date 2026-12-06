"""Invariant: a resumed run is indistinguishable from an uninterrupted one."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tests._helpers.models import ElementwiseNet

import saeflow as sf


def build_config(
    tmp_path: Path, *, name: str, max_steps: int, resume: str = "auto", mode: str = "sync"
) -> sf.RunConfig:
    return sf.RunConfig(
        name=name,
        seed=0,
        output_dir=str(tmp_path),
        backbone=sf.BackboneConfig(
            type="generic",
            hook_points=[{"name": "hidden", "module": "expand"}],
            device="cpu",
        ),
        data=sf.DataConfig(
            type="random",
            batch_size=8,
            shuffle=True,
            seed=3,
            infinite=True,
            kwargs={"num_samples": 2048, "shape": (16,)},
        ),
        runtime=sf.RuntimeConfig(mode=mode, max_steps=max_steps, device="cpu"),
        saes=[
            sf.SAEConfig(
                name="sae",
                hook="hidden",
                sae={"class": "TopKSAE", "d_sae": 64, "k": 4},
                batch_size=16,
                buffer_capacity=32,
                lr=1e-3,
                # Resampling draws from the global RNG, so an exact resume has
                # to restore RNG state too -- not only the optimizer.
                dead_feature_window=2,
                resample_dead_every=5,
            )
        ],
        logging=sf.LoggingConfig(console_every=0, jsonl=False),
        checkpoint=sf.CheckpointConfig(
            every=0, keep_last=None, resume=resume, save_at_end=True, keep_best=False
        ),
    )


def run(config: sf.RunConfig, *, max_steps: int | None = None):
    experiment = sf.Experiment.from_config(config, model=ElementwiseNet())
    try:
        summary = experiment.fit(max_steps=max_steps)
    finally:
        experiment.close()
    return experiment, summary


def snapshot(experiment: sf.Experiment) -> dict[str, torch.Tensor]:
    trainer = experiment.trainers[0]
    return {name: tensor.detach().clone() for name, tensor in trainer.sae.state_dict().items()}


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_resume_reproduces_an_uninterrupted_run(tmp_path, mode):
    """Both runtimes, because they lose data in different ways.

    Every resume test used to be sync-only, which is the one runtime where the
    producer cannot run ahead of the consumer -- and running ahead, then
    discarding what was in flight, was exactly how the async path broke this.
    """
    kwargs = {"mode": mode}
    uninterrupted, _ = run(
        build_config(tmp_path, name="full", max_steps=24, resume="never", **kwargs)
    )
    expected = snapshot(uninterrupted)

    first_half, _ = run(
        build_config(tmp_path, name="split", max_steps=12, resume="never", **kwargs)
    )
    assert first_half.trainers[0].step > 0
    partial = snapshot(first_half)
    assert not torch.equal(partial["W_dec"], expected["W_dec"])

    resumed, _ = run(build_config(tmp_path, name="split", max_steps=24, resume="auto", **kwargs))
    actual = snapshot(resumed)

    assert resumed.trainers[0].step == uninterrupted.trainers[0].step
    for key, value in expected.items():
        assert torch.equal(actual[key], value), f"{key} diverged after resume in {mode} mode"


def test_resume_restores_optimizer_and_statistics(tmp_path):
    first, _ = run(build_config(tmp_path, name="opt", max_steps=12, resume="never"))
    before = first.trainers[0]
    exp_avg = before.optimizer.state[before.sae.W_dec]["exp_avg"].clone()
    rows = int(before.stats.num_rows)

    second, _ = run(build_config(tmp_path, name="opt", max_steps=12, resume="auto"))
    after = second.trainers[0]
    assert torch.equal(after.optimizer.state[after.sae.W_dec]["exp_avg"], exp_avg)
    assert int(after.stats.num_rows) == rows


def test_resume_continues_the_data_stream(tmp_path):
    first, _ = run(build_config(tmp_path, name="stream", max_steps=10, resume="never"))
    manager = first.checkpoints
    assert manager is not None
    payload = manager.load(restore_rng=False)
    assert payload.producer["next_uid"] == 10
    assert payload.producer["source"]["position"] > 0


def test_resume_never_starts_fresh(tmp_path):
    run(build_config(tmp_path, name="fresh", max_steps=8, resume="never"))
    second, _ = run(build_config(tmp_path, name="fresh", max_steps=8, resume="never"))
    assert second._global_step == 8


def test_trainer_level_resume_is_bitwise(tmp_path):
    """The same guarantee, one level down: trainer state alone round-trips."""

    def make() -> sf.SAETrainer:
        torch.manual_seed(4)
        return sf.SAETrainer(
            "sae", "hidden", sf.TopKSAE(32, 64, k=4), batch_size=16, buffer_capacity=32, lr=1e-3
        )

    def feed(trainer: sf.SAETrainer, batches: list[sf.ActivationBatch]) -> None:
        for batch in batches:
            trainer.consume(batch)

    torch.manual_seed(99)
    stream = [
        sf.ActivationBatch(values=torch.randn(4, 8, 32), hook_name="hidden", uid=i)
        for i in range(12)
    ]

    reference = make()
    feed(reference, stream)

    interrupted = make()
    feed(interrupted, stream[:6])
    state = interrupted.state_dict()

    restored = make()
    restored.load_state_dict(state)
    feed(restored, stream[6:])

    assert restored.step == reference.step
    for key, value in reference.sae.state_dict().items():
        assert torch.equal(restored.sae.state_dict()[key], value), key


def test_partial_buffer_rows_survive_a_checkpoint():
    buffer_a = sf.ActivationBuffer(batch_size=8, capacity=16, shuffle=True, seed=2)
    buffer_a.extend(torch.randn(20, 4))
    list(buffer_a.drain())
    assert buffer_a.pending > 0

    buffer_b = sf.ActivationBuffer(batch_size=8, capacity=16, shuffle=True, seed=2)
    buffer_b.load_state_dict(buffer_a.state_dict())

    more = torch.randn(20, 4)
    buffer_a.extend(more)
    buffer_b.extend(more)
    left, right = list(buffer_a.drain()), list(buffer_b.drain())
    assert left and len(left) == len(right)
    assert all(torch.equal(x, y) for x, y in zip(left, right, strict=True))
