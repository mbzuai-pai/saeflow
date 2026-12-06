"""Taps whose shape differs from the input token grid must not lie.

Every case here was found by an adversarial architecture review as a *silent*
failure: SAEFlow trained on wrong data with no error, no warning, and no log
line the user would see. The point of these tests is that each one is now loud.
"""

from __future__ import annotations

import logging

import pytest
import torch
from torch import nn

import saeflow as sf
from saeflow._internal.errors import HookError, ShapeError
from saeflow.backbone.language import find_layer_stacks


class TwoStream(nn.Module):
    """A text tower and a vision tower with different leading dimensions."""

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.text = nn.Linear(width, width)
        self.vision = nn.Linear(width, width)
        self.width = width

    def forward(self, input_ids=None, attention_mask=None):
        batch, tokens = input_ids.shape
        text = self.text(torch.randn(batch, tokens, self.width))
        self.vision(torch.randn(5, 17, self.width))
        return text


class EncoderDecoder(nn.Module):
    """Two layer stacks, so `layers=[-1]` is ambiguous."""

    def __init__(self, d_model: int = 16, depth: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(64, d_model)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(nn.Linear(d_model, d_model) for _ in range(depth))
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(nn.Linear(d_model, d_model) for _ in range(depth))

    def forward(self, input_ids=None, attention_mask=None):
        hidden = self.embed(input_ids)
        for block in (*self.encoder.layers, *self.decoder.layers):
            hidden = block(hidden)
        return hidden


# -- provenance that does not describe the activations --------------------------


def test_a_second_stream_does_not_inherit_the_first_streams_tokens(caplog):
    backbone = sf.GenericBackbone(
        TwoStream(),
        [sf.HookPoint(name="txt", module="text"), sf.HookPoint(name="vis", module="vision")],
    )
    batch = {
        "input_ids": torch.randint(0, 50, (1, 94)),
        "attention_mask": torch.ones(1, 94, dtype=torch.long),
    }
    with caplog.at_level(logging.WARNING):
        out = backbone(batch)

    assert out["txt"].token_ids is not None, "the matching stream keeps its provenance"
    assert out["vis"].token_ids is None, "the mismatched stream must not be mislabelled"
    assert out["vis"].attention_mask is None
    assert "dropping provenance" in caplog.text


def test_the_mismatched_stream_keeps_all_its_rows():
    # Previously a 94-token mask was applied to 85 vision rows, or silently
    # ignored -- either way the row count was wrong.
    backbone = sf.GenericBackbone(TwoStream(), [sf.HookPoint(name="vis", module="vision")])
    out = backbone(
        {
            "input_ids": torch.randint(0, 50, (1, 94)),
            "attention_mask": torch.ones(1, 94, dtype=torch.long),
        }
    )
    assert out["vis"].valid_rows().values.shape == (5 * 17, 32)


def test_a_mask_that_does_not_cover_the_rows_raises():
    batch = sf.ActivationBatch(
        values=torch.randn(2, 4, 32),
        hook_name="decoder",
        attention_mask=torch.ones(2, 6, dtype=torch.long),
    )
    with pytest.raises(ShapeError, match="does not describe activations"):
        batch.valid_rows()


def test_mismatched_sample_ids_raise_on_flatten():
    batch = sf.ActivationBatch(
        values=torch.randn(2, 4, 8), hook_name="h", sample_ids=torch.arange(7)
    )
    with pytest.raises(ShapeError, match="sample_ids"):
        batch.flatten()


# -- the channel axis of a convolutional tap ------------------------------------


def test_undeclared_four_dimensional_capture_warns(caplog):
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1))
    backbone = sf.GenericBackbone(model, [sf.HookPoint(name="c", module="0")])
    with caplog.at_level(logging.WARNING):
        out = backbone(torch.randn(2, 3, 16, 16))
    assert out["c"].d_model == 16, "the last axis is still used"
    assert "channel_dim" in caplog.text, "but the user is told it is image width"


def test_declaring_the_channel_axis_gives_the_model_dimension():
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1))
    backbone = sf.GenericBackbone(model, [sf.HookPoint(name="c", module="0", channel_dim=1)])
    out = backbone(torch.randn(2, 3, 16, 16))
    assert out["c"].d_model == 8, "channels, not image width"
    assert out["c"].values.shape == (2, 16, 16, 8)


# -- choosing among several layer stacks ----------------------------------------


def test_multiple_stacks_are_reported():
    assert list(find_layer_stacks(EncoderDecoder())) == ["encoder.layers", "decoder.layers"]


def test_ambiguous_stack_choice_warns(caplog):
    with caplog.at_level(logging.WARNING):
        backbone = sf.CausalLMBackbone(EncoderDecoder(), layers=[-1])
    assert "2 layer stacks" in caplog.text
    assert backbone.hook_points[0].module == "encoder.layers.2"


def test_stack_selector_picks_the_intended_half():
    backbone = sf.CausalLMBackbone(EncoderDecoder(), layers=[-1], stack="decoder")
    assert backbone.hook_points[0].module == "decoder.layers.2"


@pytest.mark.parametrize(("selector", "match"), [("nope", "matches none"), ("layers", "ambiguous")])
def test_bad_stack_selectors_are_rejected(selector, match):
    with pytest.raises(HookError, match=match):
        sf.CausalLMBackbone(EncoderDecoder(), layers=[0], stack=selector)


def test_a_single_stack_does_not_warn(caplog):
    from tests._helpers.models import ToyCausalLM

    with caplog.at_level(logging.WARNING):
        sf.CausalLMBackbone(ToyCausalLM(), layers=[0])
    assert "layer stacks" not in caplog.text
