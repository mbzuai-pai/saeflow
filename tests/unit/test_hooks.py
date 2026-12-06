"""HookManager: resolution, capture, and failure modes."""

from __future__ import annotations

import pytest
import torch
from tests._helpers.models import ToyCausalLM, ToyMLP
from torch import nn

import saeflow as sf
from saeflow._internal.errors import HookError
from saeflow.activation.hooks import resolve_module


def test_resolve_module_by_path_and_index():
    model = ToyCausalLM()
    assert resolve_module(model, "") is model
    assert resolve_module(model, "model.layers.2") is model.model.layers[2]


def test_resolve_module_reports_available_children():
    with pytest.raises(HookError, match="available children"):
        resolve_module(ToyCausalLM(), "nope")


def test_capture_returns_tensors():
    model = ToyMLP()
    manager = sf.HookManager(model, [sf.HookPoint(name="hidden", module="1")])
    with manager.capture() as captured:
        model(torch.zeros(3, 16))
    assert captured["hidden"].shape == (3, 32)


def test_capture_input_site():
    model = ToyMLP()
    manager = sf.HookManager(model, [sf.HookPoint(name="pre", module="0", site="input")])
    with manager.capture() as captured:
        model(torch.zeros(2, 16))
    assert captured["pre"].shape == (2, 16)


def test_hooks_are_removed_after_capture():
    model = ToyMLP()
    manager = sf.HookManager(model, [sf.HookPoint(name="hidden", module="1")])
    with manager.capture():
        model(torch.zeros(1, 16))
    assert not model[1]._forward_hooks


def test_missing_fire_raises():
    model = ToyMLP()
    manager = sf.HookManager(model, [sf.HookPoint(name="hidden", module="1")])
    with pytest.raises(HookError, match="never fired"), manager.capture():
        pass


def test_tuple_output_needs_index_when_ambiguous():
    class TwoOut(nn.Module):
        def forward(self, x):
            return x, x * 2

    model = nn.Sequential(TwoOut())
    manager = sf.HookManager(model, [sf.HookPoint(name="t", module="0")])
    with pytest.raises(HookError, match="set HookPoint"), manager.capture():
        model(torch.zeros(2, 4))


def test_tuple_output_with_index():
    class TwoOut(nn.Module):
        def forward(self, x):
            return x, x * 2

    model = nn.Sequential(TwoOut())
    manager = sf.HookManager(model, [sf.HookPoint(name="t", module="0", index=1)])
    with manager.capture() as captured:
        model(torch.ones(2, 4))
    assert torch.allclose(captured["t"], torch.full((2, 4), 2.0))


def test_duplicate_names_rejected():
    with pytest.raises(HookError, match="duplicate hook names"):
        sf.HookManager(
            ToyMLP(),
            [sf.HookPoint(name="a", module="0"), sf.HookPoint(name="a", module="1")],
        )


def test_invalid_path_fails_at_construction():
    with pytest.raises(HookError):
        sf.HookManager(ToyMLP(), [sf.HookPoint(name="a", module="does.not.exist")])


def test_captured_tensors_are_detached():
    model = ToyMLP()
    manager = sf.HookManager(model, [sf.HookPoint(name="hidden", module="1")])
    with manager.capture() as captured:
        model(torch.zeros(1, 16, requires_grad=True))
    assert not captured["hidden"].requires_grad


def test_index_is_ignored_when_the_module_returns_a_bare_tensor():
    # transformers 4.x decoder layers return (hidden, ...); 5.x returns the
    # tensor. One hook definition has to work against both.
    model = ToyMLP()
    manager = sf.HookManager(model, [sf.HookPoint(name="hidden", module="1", index=0)])
    with manager.capture() as captured:
        model(torch.zeros(2, 16))
    assert captured["hidden"].shape == (2, 32)


def test_index_on_a_non_indexable_payload_still_errors():
    class MappingOut(nn.Module):
        def forward(self, x):
            return {"hidden": x}

    model = nn.Sequential(MappingOut())
    manager = sf.HookManager(model, [sf.HookPoint(name="h", module="0", index=0)])
    with pytest.raises(HookError, match="cannot be indexed"), manager.capture():
        model(torch.zeros(2, 4))
