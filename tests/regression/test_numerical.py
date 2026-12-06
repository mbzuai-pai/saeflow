"""Invariant: a fixed-seed run stays numerically stable across releases.

These tests pin the actual numbers a short training run produces. They are the
tripwire for silent behaviour changes -- a reordered update, a changed default,
an altered initialisation -- that no unit test would notice because every part
still works.

Regenerate the reference values deliberately, never reflexively:

    SAEFLOW_UPDATE_GOLDEN=1 pytest tests/regression

and record *why* they moved in ``CHANGELOG.md``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from tests._helpers.models import ElementwiseNet

import saeflow as sf

GOLDEN_PATH = Path(__file__).parent / "golden_v1.json"
UPDATE = os.environ.get("SAEFLOW_UPDATE_GOLDEN", "").lower() in {"1", "true", "yes"}

# Loose enough to absorb BLAS differences between machines, tight enough that a
# genuine change in the update rule shows up immediately.
RTOL = 2e-3
ATOL = 1e-5

D_IN = 16
D_HIDDEN = 32


def _run(architecture: str, *, steps: int = 40) -> dict[str, float]:
    sf.seed_everything(20260822, deterministic=True)
    backbone = sf.GenericBackbone(
        ElementwiseNet(D_IN, D_HIDDEN, seed=1),
        [sf.HookPoint(name="hidden", module="expand")],
        device="cpu",
    )
    data = torch.randn(8192, D_IN, generator=torch.Generator().manual_seed(7))
    source = sf.TensorDataSource(data, batch_size=16, shuffle=False, infinite=True)

    sae = sf.build_sae(
        {
            "class": architecture,
            "d_sae": 64,
            **({"k": 8} if "topk" in architecture.lower() else {}),
        },
        d_model=D_HIDDEN,
    )
    trainer = sf.SAETrainer(
        "sae",
        "hidden",
        sae,
        batch_size=32,
        buffer_capacity=64,
        shuffle_buffer=False,
        lr=1e-3,
        lr_schedule={"name": "warmup_cosine", "peak": 1e-3, "total_steps": 40, "warmup_steps": 4},
    )
    producer = sf.ActivationProducer(backbone, source, max_steps=steps)
    router = sf.ActivationRouter([trainer], hook_names=["hidden"])
    sf.build_runtime(producer, router, mode="sync").run()

    holdout = torch.randn(512, D_HIDDEN, generator=torch.Generator().manual_seed(3))
    reports = sf.EvaluationSuite([sf.MetricEvaluator(every=None, at_end=True)]).run(
        sf.EvalContext(sae=trainer.sae, step=trainer.step, batches=[holdout], stats=trainer.stats),
        final=True,
    )
    metrics = reports[0].metrics
    with torch.no_grad():
        # A plain sum over W_dec cancels: it cannot see the dictionary being
        # reordered, which is exactly what a change to resampling or to the
        # feature-selection order would do. Weighting by row and column index
        # costs one matvec and catches it.
        weights = trainer.sae.W_dec.double()
        rows = torch.arange(1, weights.shape[0] + 1, dtype=torch.float64)
        columns = torch.arange(1, weights.shape[1] + 1, dtype=torch.float64)
        checksum = float(rows @ weights @ columns)
    return {
        "steps": float(trainer.step),
        "loss": float(trainer.last_metrics["loss"]),
        "l0": float(metrics["l0"]),
        "explained_variance": float(metrics["explained_variance"]),
        "reconstruction_mse": float(metrics["reconstruction_mse"]),
        "w_dec_positional_checksum": checksum,
    }


def _golden() -> dict[str, dict[str, float]]:
    if not GOLDEN_PATH.exists():
        return {}
    return json.loads(GOLDEN_PATH.read_text())


ARCHITECTURES = ["TopKSAE", "VanillaSAE", "BatchTopKSAE"]


@pytest.mark.regression
@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_fixed_seed_run_matches_the_reference(architecture):
    actual = _run(architecture)
    reference = _golden().get(architecture)
    if reference is None:
        pytest.skip(f"no reference values for {architecture}; run with SAEFLOW_UPDATE_GOLDEN=1")
    for key, expected in reference.items():
        assert actual[key] == pytest.approx(expected, rel=RTOL, abs=ATOL), (
            f"{architecture}.{key} moved from {expected!r} to {actual[key]!r}. "
            "If the change is intended, regenerate with SAEFLOW_UPDATE_GOLDEN=1 and note it "
            "in the changelog."
        )


@pytest.mark.regression
def test_the_same_seed_reproduces_itself():
    assert _run("TopKSAE") == _run("TopKSAE")


@pytest.mark.regression
def test_a_different_seed_produces_different_weights():
    sf.seed_everything(1)
    first = sf.TopKSAE(8, 32, k=4).W_dec.clone()
    sf.seed_everything(2)
    assert not torch.equal(sf.TopKSAE(8, 32, k=4).W_dec, first)


def test_update_golden_values():
    """Rewrite the reference file when ``SAEFLOW_UPDATE_GOLDEN`` is set."""
    if not UPDATE:
        pytest.skip("set SAEFLOW_UPDATE_GOLDEN=1 to regenerate the reference values")
    GOLDEN_PATH.write_text(
        json.dumps({name: _run(name) for name in ARCHITECTURES}, indent=2, sort_keys=True) + "\n"
    )
