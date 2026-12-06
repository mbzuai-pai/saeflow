"""ActivationBatch: shape handling, provenance, immutability helpers."""

from __future__ import annotations

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import ShapeError


def make_batch(**kwargs) -> sf.ActivationBatch:
    defaults = {"values": torch.randn(2, 5, 8), "hook_name": "h"}
    defaults.update(kwargs)
    return sf.ActivationBatch(**defaults)


def test_requires_at_least_two_dims():
    with pytest.raises(ShapeError, match="at least 2 dims"):
        sf.ActivationBatch(values=torch.randn(8), hook_name="h")


def test_basic_properties():
    batch = make_batch()
    assert batch.d_model == 8
    assert batch.num_rows == 10
    assert batch.position_shape == (2, 5)
    assert not batch.is_flat
    assert batch.flatten().is_flat


def test_flatten_broadcasts_sample_level_provenance():
    batch = make_batch(
        sample_ids=torch.tensor([10, 11]),
        timesteps=torch.tensor([100, 200]),
        token_ids=torch.arange(10).reshape(2, 5),
    )
    flat = batch.flatten()
    assert flat.values.shape == (10, 8)
    assert flat.sample_ids.tolist() == [10] * 5 + [11] * 5
    assert flat.timesteps.tolist() == [100] * 5 + [200] * 5
    assert flat.token_ids.tolist() == list(range(10))


def test_flatten_is_idempotent():
    flat = make_batch().flatten()
    assert flat.flatten() is flat


def test_valid_rows_drops_padding():
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
    batch = make_batch(attention_mask=mask, sample_ids=torch.tensor([7, 8]))
    valid = batch.valid_rows()
    assert valid.values.shape == (5, 8)
    assert valid.sample_ids.tolist() == [7, 7, 7, 8, 8]


def test_valid_rows_without_mask_keeps_everything():
    assert make_batch().valid_rows().values.shape == (10, 8)


def test_select_requires_flat():
    with pytest.raises(ShapeError, match="requires a flattened batch"):
        make_batch().select(torch.tensor([0]))


def test_replace_does_not_mutate_original():
    batch = make_batch()
    other = batch.replace(uid=7)
    assert batch.uid == -1
    assert other.uid == 7
    assert other.values is batch.values


def test_to_moves_and_casts():
    batch = make_batch(sample_ids=torch.tensor([1, 2]))
    moved = batch.to(dtype=torch.float64)
    assert moved.values.dtype == torch.float64
    assert moved.sample_ids.dtype == torch.int64
    assert batch.values.dtype == torch.float32


def test_to_is_a_no_op_without_arguments():
    batch = make_batch()
    assert batch.to() is batch


def test_checksum_detects_in_place_change():
    batch = make_batch()
    before = batch.checksum()
    batch.values.add_(1.0)
    assert batch.checksum() != before


def test_checksum_detects_permutation():
    values = torch.arange(16.0).reshape(2, 8)
    a = sf.ActivationBatch(values=values, hook_name="h")
    b = sf.ActivationBatch(values=values.flip(0), hook_name="h")
    assert a.checksum()[0] == pytest.approx(b.checksum()[0])
    assert a.checksum()[1] != pytest.approx(b.checksum()[1])


def test_clone_creates_independent_storage():
    batch = make_batch()
    cloned = batch.clone()
    cloned.values.add_(1.0)
    assert not torch.equal(batch.values, cloned.values)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("resid", ("resid", "resid")),
        ("name=model.layers.3", ("name", "model.layers.3")),
        ({"name": "x", "module": "y"}, ("x", "y")),
    ],
)
def test_hookpoint_parse(spec, expected):
    hook = sf.HookPoint.parse(spec)
    assert (hook.name, hook.module) == expected


def test_hookpoint_rejects_index_and_key_together():
    with pytest.raises(ValueError, match="at most one"):
        sf.HookPoint(name="x", module="y", index=0, key="k")


def test_hookpoint_rejects_bad_site():
    with pytest.raises(ValueError, match="site must be"):
        sf.HookPoint(name="x", module="y", site="middle")
