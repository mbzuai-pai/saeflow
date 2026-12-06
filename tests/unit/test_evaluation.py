"""Metrics, evaluators, and evaluation isolation."""

from __future__ import annotations

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import ConfigError
from saeflow.evaluation.evaluator import EvalHoldout, build_evaluator
from saeflow.evaluation.metrics import (
    DecoderCosineSimilarity,
    ExplainedVariance,
    FeatureOrthogonality,
    NormalizedReconstructionError,
    build_metric,
)


@pytest.fixture
def eval_input():
    sae = sf.TopKSAE(16, 64, k=8)
    x = torch.randn(32, 16)
    out = sae(x)
    stats = sf.FeatureStatistics(64)
    stats.update(out.features, step=0)
    return sf.MetricInput(x=x, output=out, sae=sae, stats=stats, step=10)


def test_default_metrics_all_produce_numbers(eval_input):
    values = {}
    for metric in sf.default_metrics():
        values.update(metric.compute(eval_input))
    assert len(values) >= 15
    assert all(isinstance(v, float) for v in values.values())


def test_metrics_return_nothing_when_inputs_are_missing():
    empty = sf.MetricInput()
    assert NormalizedReconstructionError().compute(empty) == {}
    assert DecoderCosineSimilarity().compute(empty) == {}


def test_explained_variance_complements_the_error(eval_input):
    fvu = NormalizedReconstructionError().compute(eval_input)["normalized_reconstruction_error"]
    ev = ExplainedVariance().compute(eval_input)["explained_variance"]
    assert ev == pytest.approx(1.0 - fvu)


def test_perfect_reconstruction_explains_all_variance():
    x = torch.randn(16, 4)
    out = sf.SAEOutput(reconstruction=x.clone(), features=torch.zeros(16, 8))
    value = ExplainedVariance().compute(sf.MetricInput(x=x, output=out))
    assert value["explained_variance"] == pytest.approx(1.0)


def test_orthogonality_of_an_identity_dictionary():
    sae = sf.VanillaSAE(8, 8)
    with torch.no_grad():
        sae.W_dec.copy_(torch.eye(8))
    values = FeatureOrthogonality().compute(sf.MetricInput(sae=sae))
    assert values["orthogonality_mean_abs_cosine"] == pytest.approx(0.0, abs=1e-6)
    assert values["orthogonality_collision_rate"] == 0.0


def test_metrics_never_require_grad(eval_input):
    eval_input.sae.W_dec.requires_grad_(True)
    for metric in sf.default_metrics():
        metric.compute(eval_input)  # must not raise or warn


def test_build_metric_from_name_and_mapping():
    assert isinstance(build_metric("l0"), sf.Metric)
    assert isinstance(
        build_metric({"metric": "decoder_cosine_similarity", "sample_size": 8}), sf.Metric
    )


def test_build_metric_rejects_unnamed_mapping():
    with pytest.raises(ConfigError, match="needs a 'metric' key"):
        build_metric({"sample_size": 8})


# -- evaluators ----------------------------------------------------------------


def test_evaluator_decorator_sets_name_and_schedule():
    @sf.evaluator(every=100)
    def semantic_coherence(ctx):
        return {"coherence": 1.0}

    assert semantic_coherence.name == "semantic_coherence"
    assert semantic_coherence.should_run(100)
    assert not semantic_coherence.should_run(50)
    assert semantic_coherence.should_run(7, final=True)


def test_evaluator_at_start_is_opt_in():
    @sf.evaluator(every=10, at_start=True)
    def early(ctx):
        return {}

    assert early.should_run(0)


def test_failing_evaluator_is_reported_not_raised():
    @sf.evaluator(every=1)
    def broken(ctx):
        raise RuntimeError("intentional failure")

    sae = sf.TopKSAE(8, 16, k=2)
    suite = sf.EvaluationSuite([broken])
    reports = suite.run(sf.EvalContext(sae=sae, step=1))
    assert len(reports) == 1
    assert not reports[0].ok
    assert "intentional failure" in reports[0].error
    assert reports[0].traceback_text


def test_evaluation_restores_training_mode_and_rng():
    @sf.evaluator(every=1)
    def noisy(ctx):
        torch.randn(1000)
        return {"x": 1.0}

    sae = sf.TopKSAE(8, 16, k=2)
    sae.train()
    suite = sf.EvaluationSuite([noisy], isolate_rng=True)
    torch.manual_seed(0)
    expected = torch.randn(3)
    torch.manual_seed(0)
    suite.run(sf.EvalContext(sae=sae, step=1))
    assert torch.equal(torch.randn(3), expected)
    assert sae.training


def test_mutating_evaluator_stops_the_run():
    # Reporting and continuing would checkpoint the corrupted model and publish
    # metrics measured from it.
    @sf.evaluator(every=1)
    def mutator(ctx):
        ctx.sae.b_dec.data += 1.0
        return {"x": 1.0}

    suite = sf.EvaluationSuite([mutator])
    with pytest.raises(sf.EvaluationError, match="changed the training state"):
        suite.run(sf.EvalContext(sae=sf.TopKSAE(8, 16, k=2), step=1))


def test_mutation_detection_is_on_by_default():
    assert sf.EvaluationSuite([]).detect_mutation is True


def test_an_evaluator_that_mutates_then_raises_is_still_caught():
    # The likeliest accident, and the one an early return on the exception path
    # would skip entirely.
    @sf.evaluator(every=1)
    def broken(ctx):
        ctx.sae.b_dec.data += 1.0
        raise RuntimeError("boom")

    with pytest.raises(sf.EvaluationError):
        sf.EvaluationSuite([broken]).run(sf.EvalContext(sae=sf.TopKSAE(8, 16, k=2), step=1))


def test_resetting_the_feature_statistics_is_detected():
    # Not a parameter, but it drives dead-feature detection and resampling, so
    # a weights-only checksum would miss it.
    @sf.evaluator(every=1)
    def wipe(ctx):
        ctx.stats.reset()
        return {}

    stats = sf.FeatureStatistics(16)
    stats.update(torch.ones(4, 16), step=0)
    with pytest.raises(sf.EvaluationError):
        sf.EvaluationSuite([wipe]).run(
            sf.EvalContext(sae=sf.TopKSAE(8, 16, k=2), step=1, stats=stats)
        )


def test_the_transform_is_frozen_during_evaluation():
    # ctx.transform is offered to evaluators, and its running statistics update
    # in forward(); an unprotected push would rescale every subsequent row.
    @sf.evaluator(every=1)
    def push(ctx):
        ctx.transform(sf.ActivationBatch(torch.full((32, 8), 900.0), "h"))
        return {}

    transform = sf.ScaleToUnitNorm()
    transform.train()
    sf.EvaluationSuite([push]).run(
        sf.EvalContext(sae=sf.TopKSAE(8, 16, k=2), step=1, transform=transform)
    )
    assert float(transform.scale) == 1.0
    assert transform.training


def test_evaluator_requiring_a_backbone_is_skipped_cleanly():
    @sf.evaluator(every=1, requires_backbone=True)
    def needs_model(ctx):
        raise AssertionError("must not run")

    reports = sf.EvaluationSuite([needs_model]).run(
        sf.EvalContext(sae=sf.TopKSAE(8, 16, k=2), step=1)
    )
    assert not reports[0].ok
    assert "requires a backbone" in reports[0].error


def test_metric_evaluator_averages_over_batches():
    sae = sf.TopKSAE(8, 32, k=4)
    ctx = sf.EvalContext(sae=sae, step=10, batches=[torch.randn(16, 8), torch.randn(16, 8)])
    reports = sf.EvaluationSuite([sf.MetricEvaluator(every=10)]).run(ctx)
    assert reports[0].ok
    assert "l0" in reports[0].metrics


def test_metric_evaluator_runs_model_only_metrics_without_data():
    sae = sf.TopKSAE(8, 32, k=4)
    reports = sf.EvaluationSuite([sf.MetricEvaluator(every=10)]).run(
        sf.EvalContext(sae=sae, step=10)
    )
    assert "decoder_cosine_max" in reports[0].metrics


def test_holdout_copies_rather_than_diverting():
    holdout = EvalHoldout(capacity=8, every=1)
    rows = torch.arange(12.0).reshape(6, 2)
    holdout.maybe_capture(rows, step=0)
    assert holdout.num_rows == 6
    assert torch.equal(rows, torch.arange(12.0).reshape(6, 2))


def test_holdout_respects_capacity_and_cadence():
    holdout = EvalHoldout(capacity=4, every=2)
    holdout.maybe_capture(torch.ones(4, 2), step=1)
    assert holdout.num_rows == 0
    holdout.maybe_capture(torch.ones(4, 2), step=2)
    holdout.maybe_capture(torch.zeros(4, 2), step=4)
    assert holdout.num_rows == 4
    assert float(holdout.batches()[0].sum()) == 0.0


def test_build_evaluator_from_config():
    assert isinstance(build_evaluator("metrics"), sf.MetricEvaluator)
    assert isinstance(build_evaluator({"name": "metrics", "every": 5}), sf.MetricEvaluator)
    with pytest.raises(ConfigError, match="unknown evaluator"):
        build_evaluator({"name": "mystery"})


def test_holdout_ring_wraps_correctly():
    holdout = EvalHoldout(capacity=6, every=1)
    for i in range(5):
        holdout.maybe_capture(torch.full((4, 2), float(i)), step=i)
    assert holdout.num_rows == 6
    rows = torch.cat(holdout.batches(batch_size=6))
    assert rows.shape == (6, 2)
    # The ring must hold the six most recent rows: two of value 3, four of 4.
    assert sorted(rows[:, 0].tolist()) == [3.0, 3.0, 4.0, 4.0, 4.0, 4.0]


def test_holdout_reallocates_when_the_row_shape_changes():
    holdout = EvalHoldout(capacity=4, every=1)
    holdout.maybe_capture(torch.zeros(4, 2), step=0)
    holdout.maybe_capture(torch.ones(4, 5), step=1)
    assert holdout.num_rows == 4
    assert holdout.batches()[0].shape[-1] == 5


def test_holdout_accepts_more_rows_than_capacity():
    holdout = EvalHoldout(capacity=3, every=1)
    holdout.maybe_capture(torch.arange(20.0).reshape(10, 2), step=0)
    assert holdout.num_rows == 3
