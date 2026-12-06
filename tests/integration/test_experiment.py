"""End-to-end experiment behaviour."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from tests._helpers.models import ElementwiseNet, ToyCausalLM, elementwise_backbone, toy_source

import saeflow as sf


def base_config(tmp_path: Path, **overrides) -> sf.RunConfig:
    config = sf.RunConfig(
        name="demo",
        seed=0,
        output_dir=str(tmp_path),
        backbone=sf.BackboneConfig(
            type="generic", hook_points=[{"name": "hidden", "module": "expand"}], device="cpu"
        ),
        data=sf.DataConfig(
            type="random",
            batch_size=16,
            shuffle=False,
            infinite=True,
            kwargs={"num_samples": 4096, "shape": (16,)},
        ),
        runtime=sf.RuntimeConfig(mode="sync", max_steps=20, device="cpu"),
        saes=[
            sf.SAEConfig(
                name="topk",
                hook="hidden",
                sae={"class": "TopKSAE", "d_sae": 64, "k": 4},
                batch_size=32,
                buffer_capacity=32,
                lr=1e-3,
            )
        ],
        logging=sf.LoggingConfig(console_every=0, jsonl=True, log_every=5),
        checkpoint=sf.CheckpointConfig(every=10, keep_last=2, resume="never"),
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def test_config_driven_run_produces_artifacts(tmp_path):
    config = base_config(tmp_path)
    with sf.Experiment.from_config(config, model=ElementwiseNet()) as experiment:
        summary = experiment.fit()

    assert summary.steps == 20
    assert summary.trainer_steps == {"topk": 10}
    assert summary.rows == 20 * 16
    run_dir = Path(config.run_dir)
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert summary.checkpoint is not None and summary.checkpoint.exists()

    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    metric_records = [r for r in records if r["event"] == "metrics"]
    assert metric_records
    assert any("topk/loss" in r for r in metric_records)


def test_run_summary_reports_a_clean_ledger(tmp_path):
    with sf.Experiment.from_config(base_config(tmp_path), model=ElementwiseNet()) as experiment:
        summary = experiment.fit()
    assert summary.metrics["router/duplicates"] == 0.0
    assert summary.metrics["router/gaps"] == 0.0
    assert summary.metrics["router/topk/batches"] == 20.0


def test_several_autoencoders_share_one_backbone_pass(tmp_path):
    config = base_config(tmp_path)
    config.saes = [
        sf.SAEConfig(
            name=f"sae{i}",
            hook="hidden",
            sae={"class": "TopKSAE", "d_sae": 32 * (i + 1), "k": 2 + i},
            batch_size=32,
            buffer_capacity=32,
            lr=1e-3,
        )
        for i in range(4)
    ]
    with sf.Experiment.from_config(config, model=ElementwiseNet()) as experiment:
        summary = experiment.fit()

    assert set(summary.trainer_steps) == {"sae0", "sae1", "sae2", "sae3"}
    assert all(v == 10 for v in summary.trainer_steps.values())
    assert summary.metrics["runtime/deliveries"] == 20 * 4
    # One backbone pass per producer step, regardless of the number of consumers.
    assert summary.metrics["runtime/steps"] == 20


def test_multiple_hooks_route_independently(tmp_path):
    model = ToyCausalLM(vocab_size=32, d_model=16, num_layers=3)
    tokens = torch.randint(0, 32, (256, 8))
    source = sf.TensorDataSource(
        {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)},
        batch_size=8,
        shuffle=False,
        infinite=True,
    )
    backbone = sf.CausalLMBackbone(model, layers=[0, 2])
    trainers = [
        sf.SAETrainer(
            f"sae_{hook}", hook, sf.TopKSAE(16, 32, k=2), batch_size=32, buffer_capacity=32
        )
        for hook in backbone.hook_names
    ]
    with sf.Experiment(backbone=backbone, source=source, trainers=trainers) as experiment:
        summary = experiment.fit(max_steps=12)

    assert summary.metrics["router/sae_resid_post_0/batches"] == 12
    assert summary.metrics["router/sae_resid_post_2/batches"] == 12
    assert trainers[0].hook_name != trainers[1].hook_name


def test_evaluators_from_config_are_scheduled(tmp_path):
    config = base_config(tmp_path)
    config.saes[0].evaluators = [{"name": "metrics", "every": 2}]
    with sf.Experiment.from_config(config, model=ElementwiseNet()) as experiment:
        summary = experiment.fit()
    reports = summary.reports["topk"]
    assert reports and all(r.ok for r in reports)
    assert any(k.startswith("topk/metrics/") for k in summary.metrics)


def test_custom_python_evaluator_is_attached(tmp_path):
    @sf.evaluator(every=4)
    def custom(ctx: sf.EvalContext) -> dict[str, float]:
        return {"width": float(ctx.sae.d_sae), "rows": float(ctx.num_rows)}

    config = base_config(tmp_path)
    with sf.Experiment.from_config(
        config, model=ElementwiseNet(), extra_evaluators={"topk": [custom]}
    ) as experiment:
        summary = experiment.fit()
    assert summary.metrics["topk/custom/width"] == 64.0


def test_autotune_selects_a_plan_without_changing_results(tmp_path):
    config = base_config(tmp_path)
    config.tune = sf.TuneConfig(
        enabled=True,
        warmup_steps=1,
        measure_steps=3,
        search={"data.batch_size": [8, 16, 32], "runtime.queue_depth": [1, 2]},
        strategy="coordinate",
    )
    with sf.Experiment.from_config(config, model=ElementwiseNet()) as tuned:
        result = tuned.autotune()
        tuned_summary = tuned.fit()

    assert result is not None
    assert set(result.best) <= sf.AutoTuner.SAFE_KEYS
    assert result.best_rows_per_second > 0
    # Changing the producer batch size must not change how much data the run
    # trains on: the step budget is rescaled to hold the sample count fixed.
    assert config.runtime.max_steps * config.data.batch_size == 20 * 16

    plain = base_config(tmp_path)
    plain.name = "plain"
    with sf.Experiment.from_config(plain, model=ElementwiseNet()) as reference:
        reference_summary = reference.fit()

    assert tuned_summary.trainer_steps["topk"] == reference_summary.trainer_steps["topk"]
    torch.testing.assert_close(
        tuned.trainers[0].sae.W_dec, reference.trainers[0].sae.W_dec, atol=1e-6, rtol=1e-5
    )


def test_autotune_is_skipped_when_disabled(tmp_path):
    with sf.Experiment.from_config(base_config(tmp_path), model=ElementwiseNet()) as experiment:
        assert experiment.autotune() is None


def test_graceful_stop_checkpoints_and_reports(tmp_path):
    config = base_config(
        tmp_path, runtime=sf.RuntimeConfig(mode="sync", max_steps=100, device="cpu")
    )
    experiment = sf.Experiment.from_config(config, model=ElementwiseNet())
    original = experiment._emit_metrics

    def stop_after_a_while(runtime, *, final=False):
        if experiment._global_step >= 10:
            experiment._stop_requested = True
        return original(runtime, final=final)

    experiment._emit_metrics = stop_after_a_while  # type: ignore[method-assign]
    try:
        summary = experiment.fit()
    finally:
        experiment.close()

    assert summary.interrupted
    assert 10 <= summary.steps < 100
    assert summary.checkpoint is not None and summary.checkpoint.exists()


def test_probing_does_not_consume_training_data(tmp_path):
    backbone = elementwise_backbone()
    source = toy_source(num_samples=256, batch_size=8, shuffle=False, infinite=False)
    widths = sf.experiment.probe_widths(backbone, source)
    assert widths == {"hidden": 32}
    assert source.state_dict()["position"] == 0
    assert len(list(source)) == 32


def test_missing_model_for_a_generic_backbone_is_an_error(tmp_path):
    with pytest.raises(sf.ConfigError, match=r"requires a torch\.nn\.Module"):
        sf.Experiment.from_config(base_config(tmp_path))


def test_cli_train_runs_a_config(tmp_path, monkeypatch):
    from saeflow.cli.main import main

    config = base_config(tmp_path)
    config.backbone.type = "causal_lm"
    config.backbone.model = None
    path = sf.save_config(config, tmp_path / "config.yaml")
    # A causal-LM backbone with no model name must fail cleanly, not traceback.
    assert main(["train", str(path)]) == 2
