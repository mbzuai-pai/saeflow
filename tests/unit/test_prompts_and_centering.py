"""The prompt source and the fitted-centre transform.

A generative backbone conditions on text but tokenises it itself, so the source
that feeds it deliberately does no tokenisation. The centring transform exists
for the estimator, not the subtraction: ``RunningStandardize(center=True,
scale=False)`` already subtracts a running mean, and cannot subtract a robust one.
"""

from __future__ import annotations

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import ConfigError
from saeflow.activation.batch import ActivationBatch
from saeflow.activation.transform import MeanCenter
from saeflow.data.prompts import load_prompts, split_prompts

# -- loading -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("p.jsonl", '{"prompt": "a cat"}\n{"prompt": "a dog"}\n'),
        ("p.jsonl", '{"text": "a cat"}\n{"text": "a dog"}\n'),
        ("p.jsonl", '{"caption": "a cat"}\n{"caption": "a dog"}\n'),
        ("p.jsonl", '"a cat"\n"a dog"\n'),
        ("p.json", '["a cat", "a dog"]'),
        ("p.txt", "a cat\na dog\n"),
    ],
)
def test_prompts_load_from_every_supported_shape(tmp_path, name, body):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    assert load_prompts(path) == ["a cat", "a dog"]


def test_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "p.txt"
    path.write_text("a cat\n\n  \na dog\n", encoding="utf-8")
    assert load_prompts(path) == ["a cat", "a dog"]


def test_an_explicit_key_wins(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text('{"prompt": "short", "long": "the full caption"}\n', encoding="utf-8")
    assert load_prompts(path, key="long") == ["the full caption"]


def test_a_missing_file_says_so(tmp_path):
    with pytest.raises(ConfigError, match="prompt file not found"):
        load_prompts(tmp_path / "absent.jsonl")


def test_an_unnamed_text_field_lists_what_was_there(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text('{"id": 1, "body": "a cat"}\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="keys are \\['body', 'id'\\]"):
        load_prompts(path)


def test_a_named_key_that_is_absent_says_so(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text('{"prompt": "a cat"}\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="no key 'caption'"):
        load_prompts(path, key="caption")


# -- splitting ---------------------------------------------------------------


def test_splits_are_disjoint_and_cover_everything():
    prompts = [f"p{i}" for i in range(100)]
    train, validation, evaluation = split_prompts(prompts, fractions=[0.1, 0.05], seed=7)
    assert (len(train), len(validation), len(evaluation)) == (85, 10, 5)
    assert set(train) | set(validation) | set(evaluation) == set(prompts)
    assert not (set(train) & set(validation)) and not (set(validation) & set(evaluation))


def test_the_same_seed_gives_the_same_split():
    prompts = [f"p{i}" for i in range(50)]
    assert split_prompts(prompts, fractions=[0.2], seed=3) == split_prompts(
        prompts, fractions=[0.2], seed=3
    )


def test_a_different_seed_gives_a_different_split():
    prompts = [f"p{i}" for i in range(50)]
    a, _ = split_prompts(prompts, fractions=[0.2], seed=1)
    b, _ = split_prompts(prompts, fractions=[0.2], seed=2)
    assert a != b


def test_fractions_must_leave_something_to_train_on():
    with pytest.raises(ConfigError, match="sum below 1"):
        split_prompts(["a", "b"], fractions=[0.6, 0.5])


# -- the source --------------------------------------------------------------


def test_batches_carry_the_prompts_and_their_indices():
    source = sf.PromptSource(["a", "b", "c", "d"], batch_size=2, shuffle=False)
    batch = next(iter(source))
    assert batch["prompt"] == ["a", "b"]
    assert torch.equal(batch["sample_ids"], torch.tensor([0, 1]))


def test_the_key_can_match_the_pipeline_argument():
    source = sf.PromptSource(["a", "b"], batch_size=2, key="prompts", shuffle=False)
    assert "prompts" in next(iter(source))


def test_an_infinite_source_wraps_and_counts_epochs():
    source = sf.PromptSource(["a", "b", "c", "d"], batch_size=2, shuffle=False)
    iterator = iter(source)
    for _ in range(5):
        next(iterator)
    assert source.epoch >= 2


def test_a_finite_source_stops():
    source = sf.PromptSource(["a", "b", "c", "d"], batch_size=2, shuffle=False, infinite=False)
    assert len(list(source)) == 2


def test_a_short_tail_is_dropped_rather_than_padded():
    # A ragged final batch would change the row count per step, which the
    # buffer's chunk-invariance argument depends on not happening.
    source = sf.PromptSource(["a", "b", "c"], batch_size=2, shuffle=False, infinite=False)
    assert [b["prompt"] for b in source] == [["a", "b"]]


def test_an_empty_prompt_list_is_refused():
    with pytest.raises(ConfigError, match="at least one prompt"):
        sf.PromptSource([])


def test_the_read_position_survives_a_round_trip():
    source = sf.PromptSource([f"p{i}" for i in range(10)], batch_size=2, shuffle=False)
    iterator = iter(source)
    next(iterator), next(iterator)
    state = source.state_dict()
    restored = sf.PromptSource([f"p{i}" for i in range(10)], batch_size=2, shuffle=False)
    restored.load_state_dict(state)
    assert restored.position == source.position


def test_the_builder_reads_a_file(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text('{"prompt": "a cat"}\n{"prompt": "a dog"}\n', encoding="utf-8")
    config = sf.DataConfig(type="prompt", batch_size=2, shuffle=False, kwargs={"path": str(path)})
    source = sf.build_data_source(config)
    assert next(iter(source))["prompt"] == ["a cat", "a dog"]


def test_the_builder_says_what_it_needs():
    with pytest.raises(ConfigError, match="needs kwargs 'path'"):
        sf.build_data_source(sf.DataConfig(type="prompt"))


# -- the fitted centre -------------------------------------------------------


def _cloud(rows: int = 2000, width: int = 4, offset: float = 5.0) -> torch.Tensor:
    values = torch.randn(rows, width, generator=torch.Generator().manual_seed(0)) + offset
    values[: rows // 100] += 300.0  # one per cent of wild outliers
    return values


def _fit(chunks, **kwargs) -> MeanCenter:
    transform = MeanCenter(4, calibration_rows=2000, **kwargs)
    transform.train()
    for chunk in chunks:
        transform(ActivationBatch(values=chunk, hook_name="h"))
    return transform


def test_the_geometric_median_ignores_outliers_that_drag_the_mean():
    values = _cloud()
    robust = _fit([values]).center
    plain = _fit([values], estimator="mean").center
    assert (robust - 5.0).abs().max() < 0.1
    assert (plain - 5.0).abs().max() > 2.0


def test_the_centre_does_not_depend_on_batch_grouping():
    values = _cloud()
    assert torch.equal(_fit([values]).center, _fit(list(values.split(37))).center)


def test_it_passes_through_until_it_has_fitted():
    transform = MeanCenter(4, calibration_rows=10_000)
    transform.train()
    values = _cloud(rows=100)
    out = transform(ActivationBatch(values=values, hook_name="h"))
    assert not transform.fitted
    assert torch.equal(out.values, values)


def test_it_stops_collecting_once_fitted():
    transform = _fit([_cloud()])
    assert transform.fitted
    before = transform.center.clone()
    transform(ActivationBatch(values=_cloud(offset=99.0), hook_name="h"))
    assert torch.equal(transform.center, before)


def test_centring_is_invertible():
    transform = _fit([_cloud()])
    values = _cloud(rows=32)
    assert torch.allclose(
        transform.invert_values(transform.apply_values(values)), values, atol=1e-5
    )


def test_it_is_stateful_only_while_fitting():
    transform = MeanCenter(4, calibration_rows=2000)
    assert transform.is_stateful
    transform.train()
    transform(ActivationBatch(values=_cloud(), hook_name="h"))
    assert not transform.is_stateful


def test_the_centre_is_checkpointed():
    fitted = _fit([_cloud()])
    restored = MeanCenter(4, calibration_rows=2000)
    restored.load_state_dict(fitted.state_dict())
    assert torch.equal(restored.center, fitted.center)
    assert restored.fitted


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"estimator": "median"}, "'mean' or 'geometric_median'"),
        ({"calibration_rows": 0}, "calibration_rows must be >= 1"),
    ],
)
def test_bad_configuration_is_refused_by_name(kwargs, match):
    with pytest.raises(ConfigError, match=match):
        MeanCenter(4, **kwargs)


def test_it_is_reachable_by_registered_name():
    assert "mean_center" in sf.TRANSFORMS.names()
    built = sf.build_transform({"name": "mean_center", "d_model": 4, "estimator": "mean"})
    assert isinstance(built, MeanCenter)
