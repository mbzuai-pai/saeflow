"""Defects found by adversarial review, each with the reproduction that found it.

These are not hypotheticals. Every test here failed before the commit that
introduced it.
"""

from __future__ import annotations

import json
import logging
import pathlib

import pytest
import torch
from tests._helpers.models import ElementwiseNet
from torch import nn

import saeflow as sf
from saeflow._internal.errors import ConfigError

# -- a custom architecture produced checkpoints nobody could load ---------------


def test_a_custom_sae_round_trips_through_its_own_checkpoint(tmp_path):
    # get_config used to write type(self).__name__, but the registry is keyed by
    # the registered name. Any class whose name was not simply its key produced
    # a checkpoint that raised on load -- after hours of training.
    #
    # Registered inside the test, not at module scope: the registries are global,
    # and a module-level decorator runs at collection and leaves the name behind
    # for every other test in the session.
    @sf.SAE_REGISTRY.register("review_squared_relu")
    class _SquaredReLUSAE(sf.SAE):
        """Registered under a name deliberately unlike the class name."""

        def activate(self, pre_activation):
            return torch.relu(pre_activation) ** 2, {}

    sae = _SquaredReLUSAE(8, 16)
    assert sae.get_config()["class"] == "review_squared_relu"
    restored = sf.SAE.load_pretrained(sae.save_pretrained(tmp_path))
    assert type(restored) is _SquaredReLUSAE
    assert torch.equal(restored.W_dec, sae.W_dec)


def test_checkpoints_written_under_the_class_name_still_load():
    # Built-ins register an alias equal to the lowercased class name, so
    # checkpoints written before the fix keep working.
    sae = sf.SAE.from_config({"class": "TopKSAE", "d_model": 8, "d_sae": 16, "k": 2})
    assert isinstance(sae, sf.TopKSAE)


def test_an_unregistered_architecture_says_how_to_fix_it():
    with pytest.raises(ConfigError, match="must be registered"):
        sf.SAE.from_config({"class": "never_registered", "d_model": 8, "d_sae": 16})


# -- ActivationConsumer was a headline concept with no way to run one ------------


def _tiny_experiment(tmp_path: pathlib.Path, consumers):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))
    backbone = sf.GenericBackbone(model, [sf.HookPoint(name="hidden", module="1")])
    source = sf.TensorDataSource(torch.randn(512, 16), batch_size=16, infinite=True)
    trainer = sf.SAETrainer(
        "sae", "hidden", sf.TopKSAE(32, 128, k=8), batch_size=64, buffer_capacity=64
    )
    with sf.Experiment(
        backbone=backbone, source=source, trainers=[trainer], consumers=consumers(trainer)
    ) as run:
        return trainer, run.fit(max_steps=20)


def test_a_recorder_can_ride_the_stream_alongside_a_trainer(tmp_path):
    _trainer, summary = _tiny_experiment(
        tmp_path,
        lambda t: [sf.ActivationRecorder("dump", ["hidden"], tmp_path, rows_per_shard=200)],
    )
    assert summary.trainer_steps["sae"] > 0
    assert sorted(tmp_path.glob("*.pt")), "the recorder wrote nothing"
    assert summary.metrics["router/duplicates"] == 0
    assert summary.metrics["router/gaps"] == 0


def test_consumer_summaries_reach_the_run_metrics(tmp_path):
    _trainer, summary = _tiny_experiment(
        tmp_path,
        lambda t: [sf.FeatureExampleRecorder("catalogue", "hidden", t.sae, top_k=4)],
    )
    assert summary.metrics["catalogue/examples/rows_seen"] > 0
    assert 0.0 < summary.metrics["catalogue/examples/coverage"] <= 1.0


def test_a_consumer_clashing_with_a_trainer_name_is_rejected(tmp_path):
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))
    backbone = sf.GenericBackbone(model, [sf.HookPoint(name="hidden", module="1")])
    trainer = sf.SAETrainer("dup", "hidden", sf.TopKSAE(32, 64, k=4), batch_size=32)
    with pytest.raises(ConfigError, match="duplicate consumer name"):
        sf.Experiment(
            backbone=backbone,
            source=sf.TensorDataSource(torch.randn(64, 16), batch_size=8),
            trainers=[trainer],
            consumers=[sf.CollectingConsumer("dup", ["hidden"])],
        )


# -- keep_best was a documented no-op -------------------------------------------


def test_a_bare_monitor_resolves_to_the_one_namespaced_metric(tmp_path):
    # Metric keys are namespaced by trainer, so the documented `monitor: loss`
    # matched nothing and keep_best quietly did nothing -- while rotation went
    # on to delete the very checkpoint it was supposed to protect.
    manager = sf.CheckpointManager(tmp_path / "ck", monitor="loss", keep_best=True)
    manager.save(step=1, trainers={}, metrics={"topk/loss": 1.0})
    assert json.loads((tmp_path / "ck" / "best.json").read_text())["monitor"] == "topk/loss"


def test_an_ambiguous_monitor_names_the_candidates(tmp_path, caplog):
    manager = sf.CheckpointManager(tmp_path / "ck", monitor="loss", keep_best=True)
    with caplog.at_level(logging.WARNING):
        manager.save(step=1, trainers={}, metrics={"a/loss": 1.0, "b/loss": 2.0})
    assert "keep_best is doing nothing" in caplog.text
    assert "'a/loss', 'b/loss'" in caplog.text
    assert not (tmp_path / "ck" / "best.json").exists()


def test_the_best_marker_survives_a_restart(tmp_path):
    # _best_value lived only in memory, so a resumed run treated its first
    # checkpoint as the best ever seen and rotation deleted a better one.
    directory = tmp_path / "ck"
    first = sf.CheckpointManager(directory, monitor="topk/loss", keep_best=True)
    first.save(step=1, trainers={}, metrics={"topk/loss": 0.5})
    resumed = sf.CheckpointManager(directory, monitor="topk/loss", keep_best=True)
    assert resumed._best_value == 0.5
    resumed.save(step=2, trainers={}, metrics={"topk/loss": 9.0})
    assert json.loads((directory / "best.json").read_text())["step_dir"] == "step_000000001"


def test_a_namespaced_monitor_writes_best_json(tmp_path):
    manager = sf.CheckpointManager(tmp_path / "ck", monitor="topk/loss", keep_best=True)
    manager.save(step=1, trainers={}, metrics={"topk/loss": 1.0})
    assert (tmp_path / "ck" / "best.json").exists()


def test_a_python_run_reports_progress_and_writes_where_told(tmp_path):
    """A run built from Python used to be completely silent.

    No console output, no ``metrics.jsonl``, no checkpoints -- even with
    ``run_dir`` passed -- because both defaults short-circuited on
    ``config is None``. Meanwhile Getting started and Reading your results both
    tell the reader to open ``runs/<name>/metrics.jsonl``. The escape hatch
    (``logger=``) appears nowhere in the documentation.
    """
    run_dir = tmp_path / "my-run"
    backbone = sf.GenericBackbone(
        ElementwiseNet(16, 32, seed=0),
        [sf.HookPoint(name="hidden", module="expand")],
        device="cpu",
    )
    source = sf.TensorDataSource(torch.randn(4096, 16), batch_size=8, shuffle=False, infinite=True)
    trainer = sf.SAETrainer(
        "topk", "hidden", sf.TopKSAE(32, 64, k=4), batch_size=64, buffer_capacity=64
    )
    with sf.Experiment(
        backbone=backbone, source=source, trainers=[trainer], run_dir=run_dir, log_every=50
    ) as run:
        run.fit(200)

    metrics = run_dir / "metrics.jsonl"
    assert metrics.is_file(), "naming a run_dir did not produce a metrics file"
    assert [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
    assert sorted((run_dir / "checkpoints").glob("step_*")), "no checkpoint was written"


def test_a_python_run_without_a_run_dir_still_reports_but_writes_nothing(tmp_path, monkeypatch):
    """No run directory means no files -- but silence is still wrong."""
    monkeypatch.chdir(tmp_path)
    backbone = sf.GenericBackbone(
        ElementwiseNet(16, 32, seed=0),
        [sf.HookPoint(name="hidden", module="expand")],
        device="cpu",
    )
    source = sf.TensorDataSource(torch.randn(2048, 16), batch_size=8, shuffle=False, infinite=True)
    trainer = sf.SAETrainer(
        "topk", "hidden", sf.TopKSAE(32, 64, k=4), batch_size=64, buffer_capacity=64
    )
    with sf.Experiment(backbone=backbone, source=source, trainers=[trainer]) as run:
        run.fit(80)

    assert run.checkpoints is None
    assert not any(tmp_path.rglob("metrics.jsonl"))
    # A training loop that reports nothing at all reads as broken.
    assert not isinstance(run.logger, sf.NullLogger)
