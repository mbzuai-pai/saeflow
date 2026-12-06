"""Checkpoints, scheduler, profiler, autotuner, loggers, registry."""

from __future__ import annotations

import json

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import CheckpointError, ConfigError
from saeflow._internal.registry import Registry
from saeflow.logging.base import NullLogger
from saeflow.scheduler.scheduler import ExecutionPlan

# -- checkpoints ---------------------------------------------------------------


def test_checkpoint_round_trip(tmp_path):
    manager = sf.CheckpointManager(tmp_path / "ck")
    manager.save(step=100, trainers={"a": {"w": 1}}, config={"k": 2}, producer={"pos": 7})
    payload = manager.load()
    assert payload.step == 100
    assert payload.trainers == {"a": {"w": 1}}
    assert payload.producer == {"pos": 7}
    assert payload.config == {"k": 2}


def test_checkpoint_rotation_keeps_the_newest(tmp_path):
    manager = sf.CheckpointManager(tmp_path / "ck", keep_last=2, keep_best=False)
    for step in (100, 200, 300):
        manager.save(step=step, trainers={}, metrics={"loss": 1.0})
    assert [p.name for p in manager.list_checkpoints()] == ["step_000000200", "step_000000300"]


def test_checkpoint_keeps_the_best(tmp_path):
    manager = sf.CheckpointManager(tmp_path / "ck", keep_last=1, monitor="loss", mode="min")
    manager.save(step=100, trainers={}, metrics={"loss": 0.1})
    for step in (200, 300):
        manager.save(step=step, trainers={}, metrics={"loss": 5.0})
    names = [p.name for p in manager.list_checkpoints()]
    assert "step_000000100" in names
    best = json.loads((tmp_path / "ck" / "best.json").read_text())
    assert best["step_dir"] == "step_000000100"


def test_latest_pointer_survives_rotation(tmp_path):
    manager = sf.CheckpointManager(tmp_path / "ck", keep_last=1)
    manager.save(step=1, trainers={})
    manager.save(step=2, trainers={})
    assert manager.latest().name == "step_000000002"


def test_loading_a_missing_checkpoint(tmp_path):
    with pytest.raises(CheckpointError, match="no checkpoint found"):
        sf.CheckpointManager(tmp_path / "ck").load()


def test_incompatible_world_size_is_refused(tmp_path):
    manager = sf.CheckpointManager(tmp_path / "ck")
    manager.save(step=1, trainers={})
    other = sf.CheckpointManager(
        tmp_path / "ck", distributed=sf.DistributedContext(rank=0, world_size=2, initialized=True)
    )
    with pytest.raises(CheckpointError, match="world_size"):
        other.load()


def test_meta_json_records_provenance(tmp_path):
    manager = sf.CheckpointManager(tmp_path / "ck")
    path = manager.save(step=5, trainers={"a": {}}, metrics={"loss": 1.0})
    meta = json.loads((path / "meta.json").read_text())
    assert meta["saeflow_version"] == sf.__version__
    assert meta["trainers"] == ["a"]
    assert meta["metrics"]["loss"] == 1.0


def test_bad_mode_is_rejected(tmp_path):
    with pytest.raises(CheckpointError, match="mode must be"):
        sf.CheckpointManager(tmp_path, mode="sideways")


# -- scheduler -----------------------------------------------------------------


def test_plan_rejects_unschedulable_keys():
    with pytest.raises(ConfigError, match="not a schedulable knob"):
        ExecutionPlan().with_values({"saes.0.lr": 1e-4})


def test_plan_round_trips_through_its_dotted_keys():
    plan = ExecutionPlan(data_batch_size=32, queue_depth=4, runtime_mode="async")
    assert ExecutionPlan().with_values(plan.as_dict()) == plan


# -- placement -----------------------------------------------------------------


def test_replicated_placement_hosts_everything_everywhere():
    ctx = sf.DistributedContext(rank=0, world_size=4, initialized=True)
    plan = sf.plan_placement(["a", "b"], context=ctx, mode="replicated")
    assert plan.producer_ranks == (0, 1, 2, 3)
    assert plan.needs_gradient_sync
    assert not plan.needs_broadcast


def test_sharded_placement_assigns_one_rank_each():
    ctx = sf.DistributedContext(rank=0, world_size=4, initialized=True)
    plan = sf.plan_placement([f"s{i}" for i in range(6)], context=ctx, mode="sharded")
    assert plan.producer_ranks == (0,)
    assert not plan.needs_gradient_sync
    assert plan.needs_broadcast
    assert all(len(r) == 1 for r in plan.assignments.values())
    assert plan.trainers_for(0) == ()


def test_single_process_placement_is_trivial():
    plan = sf.plan_placement(["a"], mode="auto")
    assert (plan.mode, plan.world_size, plan.producer_ranks) == ("replicated", 1, (0,))


def test_placement_requires_trainers():
    with pytest.raises(ConfigError, match="no trainers"):
        sf.plan_placement([])


# -- profiler and autotuner ----------------------------------------------------


def test_profiler_accumulates_spans_and_counters():
    profiler = sf.Profiler()
    for _ in range(3):
        with profiler.span("backbone"):
            pass
    profiler.count("rows", 300)
    report = profiler.report()
    assert report["profile/backbone/count"] == 3.0
    assert report["profile/rows"] == 300.0
    assert report["profile/rows_per_second"] > 0
    assert "backbone" in profiler.summary()


def test_disabled_profiler_records_nothing():
    profiler = sf.Profiler(enabled=False)
    with profiler.span("x"):
        pass
    profiler.count("rows", 1)
    assert profiler.spans == {} and profiler.counters == {}


def test_autotuner_finds_the_optimum_by_coordinate_descent():
    tuner = sf.AutoTuner(
        {"runtime.queue_depth": [1, 2, 4], "data.batch_size": [8, 16, 32]},
        strategy="coordinate",
    )
    result = tuner.tune(lambda v: 100.0 * v["runtime.queue_depth"] + v["data.batch_size"])
    assert result.best == {"runtime.queue_depth": 4, "data.batch_size": 32}
    assert len(result.trials) < 9  # cheaper than the full grid
    assert result.speedup > 1


def test_autotuner_grid_matches_coordinate_result():
    search = {"runtime.queue_depth": [1, 2, 4], "data.batch_size": [8, 16, 32]}
    fn = lambda v: 100.0 * v["runtime.queue_depth"] + v["data.batch_size"]  # noqa: E731
    grid = sf.AutoTuner(search, strategy="grid").tune(fn)
    coordinate = sf.AutoTuner(search, strategy="coordinate").tune(fn)
    assert grid.best == coordinate.best


def test_autotuner_refuses_semantic_knobs():
    with pytest.raises(ConfigError, match="change training semantics"):
        sf.AutoTuner({"saes.0.batch_size": [1024, 2048]})


def test_autotuner_survives_a_failing_trial():
    def measure(values):
        if values["runtime.queue_depth"] == 2:
            raise RuntimeError("out of memory")
        return float(values["runtime.queue_depth"])

    result = sf.AutoTuner({"runtime.queue_depth": [1, 2, 4]}).tune(measure)
    assert result.best == {"runtime.queue_depth": 4}
    assert any(not t.ok for t in result.trials)


def test_autotuner_respects_the_trial_cap():
    tuner = sf.AutoTuner({"runtime.queue_depth": [1, 2, 4, 8]}, max_trials=2)
    assert len(tuner.tune(lambda v: float(v["runtime.queue_depth"])).trials) == 2


# -- loggers -------------------------------------------------------------------


def test_jsonl_logger_writes_records(tmp_path):
    logger = sf.JSONLinesLogger(tmp_path / "m.jsonl")
    logger.log_config({"a": 1})
    logger.log_metrics({"loss": 1.5}, step=3)
    logger.finish()
    records = [json.loads(line) for line in (tmp_path / "m.jsonl").read_text().splitlines()]
    assert records[0]["event"] == "config"
    assert records[1]["loss"] == 1.5 and records[1]["step"] == 3


def test_multi_logger_disables_a_failing_sink(caplog):
    class Broken(NullLogger):
        def log_metrics(self, metrics, *, step):
            raise RuntimeError("network down")

    good = sf.JSONLinesLogger.__new__(sf.JSONLinesLogger)  # not used; keeps the type import honest
    del good
    seen: list[int] = []

    class Recording(NullLogger):
        def log_metrics(self, metrics, *, step):
            seen.append(step)

    logger = sf.MultiLogger([Broken(), Recording()])
    with caplog.at_level("WARNING"):
        logger.log_metrics({"a": 1.0}, step=1)
        logger.log_metrics({"a": 2.0}, step=2)
    assert seen == [1, 2]
    assert "network down" in caplog.text


def test_console_logger_respects_its_interval(caplog):
    logger = sf.ConsoleLogger(every=2)
    with caplog.at_level("INFO"):
        logger.log_metrics({"sae/loss": 1.0}, step=1)
        assert "step" not in caplog.text
        logger.log_metrics({"sae/loss": 1.0}, step=2)
    assert "sae/loss" in caplog.text


# -- registry ------------------------------------------------------------------


def test_registry_is_case_insensitive_and_rejects_duplicates():
    registry: Registry[type] = Registry("widget")

    @registry.register("Square")
    class Square:
        pass

    assert registry.get("square") is Square
    assert "SQUARE" in registry
    with pytest.raises(ConfigError, match="already registered"):
        registry.register("square", Square)


def test_registry_error_lists_known_names():
    registry: Registry[int] = Registry("thing")
    registry.register("a", 1)
    with pytest.raises(ConfigError, match=r"registered names: \['a'\]"):
        registry.get("b")


def test_broadcast_handles_non_contiguous_parameters():
    # Single-process broadcast is a no-op, but the guard must not corrupt the
    # tensor -- the distributed path relies on the copy-back being correct.
    import torch.nn as nn

    module = nn.Linear(4, 4)
    with torch.no_grad():
        module.weight.data = module.weight.data.T.clone()  # non-contiguous
    assert not module.weight.data.is_contiguous()
    before = module.weight.data.clone()
    sf.DistributedContext.single_process().broadcast_module_(module)
    assert torch.equal(module.weight.data, before)
