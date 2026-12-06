"""SAEFlow and `sae-diffusion` must compute the same update.

The two libraries were written independently, and one of them is the reference
for work already done. Given the same activations, the same initial weights, and
matched hyper-parameters, they should agree to float32 noise -- and where they
cannot, the reason must be a named design choice rather than a mystery.

Skipped unless ``SAEFLOW_SAE_DIFFUSION_SRC`` points at a checkout, since a public
package cannot depend on a private one. ``scripts/compare_sae_diffusion.py`` is
the same comparison as a standalone tool.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

import saeflow as sf

SOURCE = os.environ.get("SAEFLOW_SAE_DIFFUSION_SRC")

pytestmark = pytest.mark.skipif(
    not SOURCE, reason="set SAEFLOW_SAE_DIFFUSION_SRC to a sae-diffusion src/ directory"
)

if SOURCE and SOURCE not in sys.path:
    sys.path.insert(0, str(Path(SOURCE)))

D_MODEL, EXPANSION, K, BATCH, STEPS, LR = 32, 8, 8, 128, 60, 1e-4


def _pair(*, unit_norm: bool, auxk: float, dead_tokens: int) -> tuple[object, sf.SAETrainer]:
    """Build both autoencoders with identical weights and matched settings."""
    from sae_diffusion.sae.topk import TopKSAE, TopKSAEConfig

    torch.manual_seed(0)
    reference = TopKSAE(
        TopKSAEConfig(
            input_dim=D_MODEL, expansion_factor=EXPANSION, top_k=K, decoder_unit_norm=unit_norm
        )
    )
    sae = sf.TopKSAE(
        D_MODEL,
        D_MODEL * EXPANSION,
        k=K,
        post_activation="relu",
        normalize_decoder=unit_norm,
        # The reference renormalises after the step without projecting the
        # parallel gradient component out first.
        project_decoder_grad=False,
        apply_b_dec_to_input=True,
        tied_init=False,
    )
    with torch.no_grad():
        sae.W_enc.copy_(reference.encoder.weight.T)
        sae.b_enc.copy_(reference.encoder.bias)
        sae.W_dec.copy_(reference.decoder.weight.T)
        sae.b_dec.copy_(reference.decoder.bias)

    terms: list[sf.Loss] = [sf.ReconstructionLoss("mse")]
    if auxk:
        # The reference averages the auxiliary error over every element; SAEFlow
        # sums over d_model and averages over rows, d_model times larger.
        terms.append(sf.AuxiliaryTopKLoss(coefficient=auxk / D_MODEL, k_aux=K, normalize=False))
    trainer = sf.SAETrainer(
        "compared",
        "hook",
        sae,
        batch_size=1,
        lr=LR,
        optimizer={"name": "adamw", "weight_decay": 0.01},
        loss=sf.CompositeLoss(terms) if len(terms) > 1 else terms[0],
        dead_feature_window=max(dead_tokens // BATCH, 1),
        dead_check_every=1,
        grad_clip=None,  # the reference does not clip
        log_every=0,
    )
    return reference, trainer


def _divergence(*, unit_norm: bool, auxk: float = 0.0, dead_tokens: int = 10**9) -> float:
    """Return the largest relative per-step loss divergence over a short run."""
    from sae_diffusion.sae.auxk import DeadFeatureTracker
    from sae_diffusion.sae.losses import mse_loss

    reference, trainer = _pair(unit_norm=unit_norm, auxk=auxk, dead_tokens=dead_tokens)
    optimizer = torch.optim.AdamW(reference.parameters(), lr=LR)
    tracker = DeadFeatureTracker(D_MODEL * EXPANSION, examples_until_dead=dead_tokens)

    torch.manual_seed(1)
    activations = torch.randn(STEPS * BATCH, D_MODEL) + torch.randn(D_MODEL)

    worst = 0.0
    for step in range(STEPS):
        x = activations[step * BATCH : (step + 1) * BATCH]
        optimizer.zero_grad(set_to_none=True)
        output = reference(x, dead_feature_mask=tracker.dead_mask if auxk else None)
        loss = mse_loss(output.x_hat, x)
        if auxk:
            loss = loss + auxk * output.auxk_loss
        loss.backward()
        optimizer.step()
        if unit_norm:
            reference.normalize_decoder_columns()
        tracker.update(output.active_feature_indices.detach(), batch_tokens=x.shape[0])

        theirs, ours = float(loss.detach()), float(trainer.train_step(x).loss)
        worst = max(worst, abs(theirs - ours) / max(abs(theirs), 1e-12))
    return worst


def test_the_forward_and_loss_agree_on_the_very_first_step():
    """Before any update, the two must compute the same number exactly."""
    from sae_diffusion.sae.losses import mse_loss

    reference, trainer = _pair(unit_norm=True, auxk=0.0, dead_tokens=10**9)
    torch.manual_seed(1)
    x = torch.randn(BATCH, D_MODEL)
    with torch.no_grad():
        theirs = float(mse_loss(reference(x).x_hat, x))
        ours = float(trainer.loss(x, trainer.sae(x), sf.LossContext(step=0, sae=trainer.sae)).total)
    assert theirs == ours, f"{theirs!r} != {ours!r}"


@pytest.mark.parametrize("unit_norm", [False, True], ids=["no-unit-norm", "unit-norm"])
def test_the_reconstruction_path_agrees_to_float32_noise(unit_norm):
    worst = _divergence(unit_norm=unit_norm)
    assert worst < 2e-6, f"max relative loss divergence {worst:.3e}"


def test_the_auxiliary_path_agrees_when_features_are_actually_dead():
    # A window short enough that the mask populates partway through, so the
    # auxiliary term is genuinely non-zero rather than short-circuiting.
    worst = _divergence(unit_norm=True, auxk=0.03125, dead_tokens=BATCH * 20)
    assert worst < 2e-6, f"max relative loss divergence {worst:.3e}"


def test_gradient_clipping_is_the_difference_when_left_at_its_default():
    """The default that made them diverge, pinned so the docs stay true.

    SAEFlow clips at 1.0 and the reference does not clip at all. Reproducing
    another implementation means turning it off, and that is worth stating in a
    test rather than in a comment.
    """
    _, trainer = _pair(unit_norm=True, auxk=0.0, dead_tokens=10**9)
    assert trainer.grad_clip is None
    assert sf.SAETrainer("t", "h", trainer.sae, batch_size=1).grad_clip == 1.0
