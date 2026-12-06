"""Activation transforms."""

from __future__ import annotations

import math

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import ConfigError
from saeflow.activation.transform import DropPositions, RunningStandardize, build_transform


def batch(values=None, **kwargs) -> sf.ActivationBatch:
    return sf.ActivationBatch(
        values=torch.randn(3, 6, 8) if values is None else values, hook_name="h", **kwargs
    )


def test_identity_returns_same_object():
    b = batch()
    assert sf.Identity()(b) is b


def test_flatten_produces_rows():
    assert sf.Flatten()(batch()).values.shape == (18, 8)


def test_select_valid_tokens_drops_padding_and_bos():
    mask = torch.ones(3, 6, dtype=torch.long)
    mask[:, 4:] = 0
    out = sf.SelectValidTokens(drop_first=1)(batch(attention_mask=mask))
    assert out.values.shape == (9, 8)  # 3 samples x (4 real - 1 bos)


def test_select_valid_tokens_rejects_impossible_slice():
    with pytest.raises(ConfigError, match="leave no positions"):
        sf.SelectValidTokens(drop_first=4, drop_last=3)(batch())


def test_cast_dtype():
    out = sf.CastDType("bfloat16")(batch())
    assert out.values.dtype == torch.bfloat16


def test_cast_dtype_is_a_no_op_when_matching():
    b = batch()
    assert sf.CastDType(torch.float32)(b) is b


def test_scale_to_unit_norm_hits_target():
    transform = sf.ScaleToUnitNorm()
    transform.train()
    out = transform(batch(torch.randn(64, 8) * 17.0))
    assert float(out.values.norm(dim=-1).mean()) == pytest.approx(math.sqrt(8), rel=1e-4)


def test_scale_to_unit_norm_freezes_in_eval():
    transform = sf.ScaleToUnitNorm()
    transform.train()
    transform(batch(torch.randn(64, 8) * 5.0))
    frozen = float(transform.scale)
    transform.eval()
    transform(batch(torch.randn(64, 8) * 500.0))
    assert float(transform.scale) == frozen


def test_scale_state_survives_a_round_trip():
    a, b = sf.ScaleToUnitNorm(), sf.ScaleToUnitNorm()
    a.train()
    a(batch(torch.randn(32, 8) * 3.0))
    b.load_state_dict(a.state_dict())
    assert float(b.scale) == float(a.scale)


def test_running_standardize_centres_and_scales():
    transform = RunningStandardize(8)
    transform.train()
    values = torch.randn(4096, 8) * 3.0 + 5.0
    out = transform(batch(values))
    assert float(out.values.mean().abs()) < 0.05
    assert float(out.values.std()) == pytest.approx(1.0, abs=0.05)


def test_drop_positions_slices():
    out = DropPositions(1, 4)(batch())
    assert out.values.shape == (3, 3, 8)


def test_compose_applies_in_order():
    pipeline = sf.Compose([sf.Flatten(), sf.CastDType("float64")])
    out = pipeline(batch())
    assert out.values.shape == (18, 8)
    assert out.values.dtype == torch.float64


def test_transforms_do_not_mutate_input():
    b = batch()
    before = b.checksum()
    sf.Compose([sf.Flatten(), sf.ScaleToUnitNorm(), sf.CastDType("float64")])(b)
    assert b.checksum() == before


@pytest.mark.parametrize(
    "spec",
    [None, "flatten", {"name": "cast_dtype", "dtype": "float32"}, ["flatten", "identity"]],
)
def test_build_transform_accepts_specs(spec):
    assert isinstance(build_transform(spec), sf.ActivationTransform)


def test_build_transform_rejects_unnamed_mapping():
    with pytest.raises(ConfigError, match="needs a 'name' key"):
        build_transform({"dtype": "float32"})
