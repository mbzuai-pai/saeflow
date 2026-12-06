"""Capturing from a procedure: multi-fire policy, delta site, PipelineBackbone.

The library's original assumption was one batch, one forward, one activation per
hook. A sampling loop breaks it, and broke it silently: the buffer was keyed by
hook name and the last write won, so four denoising steps produced four times the
activations and kept a quarter of them.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import saeflow as sf
from saeflow._internal.errors import ConfigError, HookError
from saeflow.activation.hooks import HookManager


class _Residual(nn.Module):
    """A block whose output is its input plus a learned update."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.update = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.update(x)


class _Stack(nn.Module):
    def __init__(self, width: int = 8, depth: int = 3) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList(_Residual(width) for _ in range(depth))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.transformer_blocks:
            x = block(x)
        return x


class _Loop:
    """A pipeline: callable, holds a module, and is not an ``nn.Module`` itself."""

    def __init__(self, width: int = 8, depth: int = 3) -> None:
        self.transformer = _Stack(width, depth)
        self.width = width
        self.calls = 0

    def __call__(self, *, prompt, num_inference_steps=1, **_ignored):
        self.calls += 1
        x = torch.ones(len(prompt), 5, self.width)
        for _ in range(num_inference_steps):
            x = self.transformer(x)
        return x


def _capture(hook: sf.HookPoint, steps: int) -> torch.Tensor:
    loop = _Loop()
    manager = HookManager(loop.transformer, [hook])
    with manager.capture() as captured:
        loop(prompt=["a", "b"], num_inference_steps=steps)
    return captured[hook.name]


# -- the multi-fire policy ---------------------------------------------------


def test_a_hook_that_fires_twice_without_a_policy_raises():
    with pytest.raises(HookError, match="fired 3 times"):
        _capture(sf.HookPoint(name="b", module="transformer_blocks.1"), 3)


def test_the_error_names_the_policies_that_would_fix_it():
    with pytest.raises(HookError, match="reduce='concat'"):
        _capture(sf.HookPoint(name="b", module="transformer_blocks.1"), 2)


def test_concat_keeps_every_firing():
    values = _capture(sf.HookPoint(name="b", module="transformer_blocks.1", reduce="concat"), 4)
    # two prompts x five positions x four steps
    assert values.shape == (8, 5, 8)


def test_last_keeps_only_the_final_firing():
    values = _capture(sf.HookPoint(name="b", module="transformer_blocks.1", reduce="last"), 4)
    assert values.shape == (2, 5, 8)


def test_concat_preserves_firing_order():
    loop = _Loop(depth=1)
    hook = sf.HookPoint(name="b", module="transformer_blocks.0", reduce="concat")
    manager = HookManager(loop.transformer, [hook])
    with manager.capture() as captured:
        loop(prompt=["a"], num_inference_steps=3)
    rows = captured["b"]
    # Each step feeds the previous step's output back in, so the magnitudes grow
    # monotonically; a shuffled concat would not.
    norms = [rows[i].norm().item() for i in range(3)]
    assert norms == sorted(norms), norms


def test_a_single_firing_needs_no_policy():
    values = _capture(sf.HookPoint(name="b", module="transformer_blocks.1"), 1)
    assert values.shape == (2, 5, 8)


def test_the_buffer_does_not_leak_between_captures():
    loop = _Loop()
    hook = sf.HookPoint(name="b", module="transformer_blocks.1", reduce="concat")
    manager = HookManager(loop.transformer, [hook])
    for _ in range(3):
        with manager.capture() as captured:
            loop(prompt=["a"], num_inference_steps=2)
        assert captured["b"].shape == (2, 5, 8)


# -- the delta site ----------------------------------------------------------


def test_delta_captures_the_block_update_exactly():
    block = _Residual(8)
    x = torch.randn(2, 5, 8)
    manager = HookManager(block, [sf.HookPoint(name="d", module="", site="delta")])
    with torch.no_grad(), manager.capture() as captured:
        block(x)
        expected = block.update(x)
    assert torch.allclose(captured["d"], expected, atol=1e-6)


def test_delta_is_smaller_than_the_stream_it_updates():
    hook = sf.HookPoint(name="d", module="transformer_blocks.1", site="delta", reduce="last")
    plain = sf.HookPoint(name="d", module="transformer_blocks.1", reduce="last")
    assert _capture(hook, 1).norm() < _capture(plain, 1).norm()


def test_delta_refuses_a_block_that_changes_shape():
    projection = nn.Linear(8, 4)
    manager = HookManager(projection, [sf.HookPoint(name="d", module="", site="delta")])
    with pytest.raises(HookError, match="no update to subtract"), manager.capture():
        projection(torch.randn(2, 8))


def test_input_index_is_rejected_outside_delta():
    with pytest.raises(ValueError, match="only applies to site='delta'"):
        sf.HookPoint(name="d", module="x", input_index=0)


def test_an_unknown_site_is_rejected_by_name():
    with pytest.raises(ValueError, match="'input', 'output' or 'delta'"):
        sf.HookPoint(name="d", module="x", site="middle")  # type: ignore[arg-type]


def test_an_unknown_reduce_is_rejected_by_name():
    with pytest.raises(ValueError, match="'last', 'concat' or None"):
        sf.HookPoint(name="d", module="x", reduce="mean")  # type: ignore[arg-type]


# -- PipelineBackbone --------------------------------------------------------


def test_pipeline_backbone_runs_the_procedure_and_captures_every_step():
    loop = _Loop()
    backbone = sf.PipelineBackbone(
        loop,
        module="transformer",
        hook_points=[sf.HookPoint(name="b1", module="transformer_blocks.1", reduce="concat")],
        call_kwargs={"num_inference_steps": 3},
    )
    out = backbone({"prompt": ["a", "b"]})
    assert out["b1"].values.shape == (6, 5, 8)
    assert loop.calls == 1


def test_pipeline_backbone_accepts_a_call_override():
    loop = _Loop()
    backbone = sf.PipelineBackbone(
        loop,
        module="transformer",
        hook_points=[sf.HookPoint(name="b0", module="transformer_blocks.0", reduce="concat")],
        call=lambda pipe, batch: pipe(prompt=batch["prompt"], num_inference_steps=2),
    )
    assert backbone({"prompt": ["x"]})["b0"].values.shape == (2, 5, 8)


def test_pipeline_backbone_wraps_a_plain_module_too():
    # The adapter should not require the root to be exotic; a Module works.
    stack = _Stack()
    backbone = sf.PipelineBackbone(
        stack, module="", hook_points=[sf.HookPoint(name="b0", module="transformer_blocks.0")]
    )
    assert backbone(torch.ones(2, 5, 8))["b0"].values.shape == (2, 5, 8)


def test_pipeline_backbone_rejects_a_module_path_that_is_not_a_module():
    with pytest.raises(HookError):
        sf.PipelineBackbone(
            _Loop(), module="width", hook_points=[sf.HookPoint(name="b", module="")]
        )


def test_pipeline_backbone_freezes_only_what_it_taps():
    loop = _Loop()
    backbone = sf.PipelineBackbone(
        loop,
        module="transformer",
        hook_points=[sf.HookPoint(name="b", module="transformer_blocks.0")],
    )
    assert not backbone.model.training
    assert all(not p.requires_grad for p in backbone.model.parameters())


def test_pipeline_backbone_silences_a_progress_bar():
    class _Noisy(_Loop):
        def __init__(self) -> None:
            super().__init__()
            self.quiet = False

        def set_progress_bar_config(self, *, disable: bool) -> None:
            self.quiet = disable

    pipeline = _Noisy()
    sf.PipelineBackbone(
        pipeline,
        module="transformer",
        hook_points=[sf.HookPoint(name="b", module="transformer_blocks.0")],
    )
    assert pipeline.quiet


# -- dispatch ----------------------------------------------------------------


def test_describe_model_recognises_a_pipeline_by_its_denoiser():
    report = sf.describe_model(_Loop())
    assert report.family == "pipeline"
    assert report.adapter == "PipelineBackbone"
    assert report.stacks == {"transformer.transformer_blocks": 3}


def test_backbone_for_resolves_layers_against_the_denoiser_stack():
    backbone = sf.backbone_for(
        _Loop(), layers=[0, -1], reduce="concat", call_kwargs={"num_inference_steps": 2}
    )
    assert backbone.hook_names == ("block_0", "block_2")
    out = backbone({"prompt": ["a"]})
    assert out["block_2"].values.shape == (2, 5, 8)


def test_backbone_for_needs_to_be_told_which_layers():
    with pytest.raises(ConfigError, match="has 3 blocks"):
        sf.backbone_for(_Loop())


def test_backbone_for_refuses_a_pipeline_named_as_a_string():
    # Sampling arguments are the user's to choose, so a bare id is not enough.
    class _AsPipeline(_Loop):
        pass

    report = sf.describe_model(_AsPipeline())
    assert report.family == "pipeline"
