"""The README's flagship example, executed against a local model.

The example itself opts out of `test_documented_snippets_run` because it
downloads pythia-70m and trains twenty thousand steps. That is a reasonable
thing to show a reader and an unreasonable thing to run in CI -- but "the first
program on the front page is never executed" is how a front door quietly stops
working. This runs the same program, with the same calls in the same order,
against a model small enough to build in memory.

`test_documented_names_exist` and `test_documented_signatures` cover the two
ways the printed version could drift from this one: a renamed symbol and a
renamed keyword.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

import saeflow as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests._helpers.models import ToyCausalLM


def test_the_front_page_program_runs(tmp_path):
    model = ToyCausalLM(vocab_size=64, d_model=32, num_layers=6)
    tokens = torch.randint(0, 64, (512, 16))
    backbone = sf.CausalLMBackbone(model, layers=[3, 5])
    source = sf.TensorDataSource(
        {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)},
        batch_size=16,
        shuffle=False,
        infinite=True,
    )

    trainers = [
        sf.SAETrainer("topk64_l3", "resid_post_3", sf.TopKSAE(32, 128, k=8)),
        sf.SAETrainer("topk32_l3", "resid_post_3", sf.TopKSAE(32, 128, k=4)),
        sf.SAETrainer("relu_l5", "resid_post_5", sf.VanillaSAE(32, 128)),
    ]

    with sf.Experiment(
        backbone=backbone, source=source, trainers=trainers, run_dir=tmp_path
    ) as run:
        # The defaults buffer 32_768 rows before the first optimizer step, so a
        # short run trains nothing at all -- which is what a reader trying the
        # front page on a small corpus would hit, and worth pinning here.
        summary = run.fit(max_steps=140)

    # Three autoencoders, two hooks, one backbone pass per step.
    assert summary.steps == 140
    assert set(summary.trainer_steps) == {"topk64_l3", "topk32_l3", "relu_l5"}
    assert all(steps > 0 for steps in summary.trainer_steps.values())
    for name in summary.trainer_steps:
        assert summary.metrics[f"router/{name}/batches"] == 140
    assert summary.metrics["router/duplicates"] == 0
    assert summary.metrics["router/gaps"] == 0
