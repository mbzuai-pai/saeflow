"""Train the same autoencoder twice -- once per library -- on identical batches.

The question is narrow and worth answering exactly: given the same activations,
the same initial weights, and the same hyper-parameters, do SAEFlow and
`sae-diffusion` compute the same update? Anything else -- capture, buffering,
scheduling -- is held constant by construction here, so a divergence is a
difference in the training mathematics and nothing else.

    PYTHONPATH=<sae-diffusion>/src python scripts/compare_sae_diffusion.py --steps 200

Reports the maximum relative divergence in per-step loss and the final metrics
from both. Exits non-zero if any comparison exceeds its tolerance.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import torch

import saeflow as sf

TOLERANCE = 2e-6


def reference_sae(d_model: int, expansion: int, k: int, *, unit_norm: bool, seed: int) -> Any:
    """Build `sae-diffusion`'s TopKSAE."""
    from sae_diffusion.sae.topk import TopKSAE, TopKSAEConfig

    torch.manual_seed(seed)
    return TopKSAE(
        TopKSAEConfig(
            input_dim=d_model,
            expansion_factor=expansion,
            top_k=k,
            decoder_unit_norm=unit_norm,
        )
    )


def matching_saeflow_sae(reference: Any, *, unit_norm: bool) -> sf.TopKSAE:
    """Build SAEFlow's TopKSAE and copy the reference's weights into it.

    The two parameterise the same function differently -- ``nn.Linear`` pairs
    against bare ``W_enc``/``W_dec`` -- so the decoder transposes. Copying rather
    than re-seeding removes initialisation from the comparison entirely: any
    divergence after this is the update, not the starting point.
    """
    sae = sf.TopKSAE(
        reference.config.input_dim,
        reference.config.n_features,
        k=reference.config.top_k,
        post_activation="relu",
        normalize_decoder=unit_norm,
        # sae-diffusion renormalises the decoder after the step but does not
        # project the parallel gradient component out beforehand.
        project_decoder_grad=False,
        apply_b_dec_to_input=True,
        tied_init=False,
    )
    with torch.no_grad():
        sae.W_enc.copy_(reference.encoder.weight.T)
        sae.b_enc.copy_(reference.encoder.bias)
        sae.W_dec.copy_(reference.decoder.weight.T)
        sae.b_dec.copy_(reference.decoder.bias)
    return sae


def matching_trainer(
    sae: sf.TopKSAE, *, lr: float, auxk: float, window: int, batch_size: int
) -> sf.SAETrainer:
    """Wrap the autoencoder in the trainer, configured like the reference.

    ``sae-diffusion`` uses ``torch.optim.AdamW`` at its default weight decay of
    0.01, computes reconstruction as a mean over every element, and expresses the
    auxiliary term the same way -- where SAEFlow sums over ``d_model`` and
    averages over rows, which is ``d_model`` times larger. The coefficient is
    scaled to compensate rather than the loss being rewritten.

    Two more units to reconcile: the reference counts a feature dead after so
    many *tokens*, SAEFlow after so many *steps*, and SAEFlow recomputes the mask
    every hundred steps by default where the reference recomputes it every step.
    """
    terms: list[sf.Loss] = [sf.ReconstructionLoss("mse")]
    if auxk > 0:
        terms.append(
            sf.AuxiliaryTopKLoss(coefficient=auxk / sae.d_model, k_aux=sae.k, normalize=False)
        )
    return sf.SAETrainer(
        "compared",
        "hook",
        sae,
        # train_step is driven directly, so the buffer never sees a batch; this
        # only has to be a legal value.
        batch_size=1,
        lr=lr,
        optimizer={"name": "adamw", "weight_decay": 0.01},
        loss=sf.CompositeLoss(terms) if len(terms) > 1 else terms[0],
        dead_feature_window=max(window // batch_size, 1),
        dead_check_every=1,
        # sae-diffusion does not clip; SAEFlow defaults to 1.0, which is the
        # whole divergence once the gradient norm exceeds it.
        grad_clip=None,
        log_every=0,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run both trainers over the same batches and return the comparison."""
    from sae_diffusion.sae.auxk import DeadFeatureTracker
    from sae_diffusion.sae.losses import explained_variance, mse_loss

    torch.manual_seed(args.seed)
    if args.activations:
        activations = torch.load(args.activations, map_location="cpu").float()
        needed = args.steps * args.batch_size
        if activations.shape[0] < needed:
            reps = -(-needed // activations.shape[0])
            activations = activations.repeat(reps, 1)
        activations = activations[:needed]
        args.d_model = activations.shape[1]
    else:
        activations = torch.randn(args.steps * args.batch_size, args.d_model) * args.scale
        activations += torch.randn(args.d_model) * args.scale  # an off-centre cloud

    reference = reference_sae(
        args.d_model, args.expansion, args.k, unit_norm=not args.no_unit_norm, seed=args.seed
    )
    optimizer = torch.optim.AdamW(reference.parameters(), lr=args.lr)
    tracker = DeadFeatureTracker(reference.config.n_features, examples_until_dead=args.dead_window)

    sae = matching_saeflow_sae(reference, unit_norm=not args.no_unit_norm)
    trainer = matching_trainer(
        sae, lr=args.lr, auxk=args.auxk, window=args.dead_window, batch_size=args.batch_size
    )

    losses: list[tuple[float, float]] = []
    for step in range(args.steps):
        x = activations[step * args.batch_size : (step + 1) * args.batch_size]

        # -- the reference, transcribed from SAETrainer.enqueue_update ---------
        optimizer.zero_grad(set_to_none=True)
        mask = tracker.dead_mask if args.auxk > 0 else None
        output = reference(x, dead_feature_mask=mask)
        reference_loss = mse_loss(output.x_hat, x)
        if args.auxk > 0:
            reference_loss = reference_loss + args.auxk * output.auxk_loss
        reference_loss.backward()
        optimizer.step()
        if not args.no_unit_norm:
            reference.normalize_decoder_columns()
        tracker.update(output.active_feature_indices.detach(), batch_tokens=x.shape[0])

        # -- SAEFlow's own training step --------------------------------------
        result = trainer.train_step(x)
        losses.append((float(reference_loss.detach()), float(result.loss)))

    with torch.no_grad():
        reference_final = reference(activations[: args.batch_size])
        saeflow_final = sae(activations[: args.batch_size])
        report = {
            "reference_explained_variance": float(
                explained_variance(reference_final.x_hat, activations[: args.batch_size])
            ),
            "saeflow_explained_variance": float(
                explained_variance(saeflow_final.reconstruction, activations[: args.batch_size])
            ),
            "max_relative_loss_divergence": max(abs(a - b) / max(abs(a), 1e-12) for a, b in losses),
            "first_step": losses[0],
            "last_step": losses[-1],
            "dead_features": int(tracker.dead_mask.sum()),
            "max_weight_divergence": max(
                float((sae.W_enc - reference.encoder.weight.T).abs().max()),
                float((sae.W_dec - reference.decoder.weight.T).abs().max()),
                float((sae.b_enc - reference.encoder.bias).abs().max()),
                float((sae.b_dec - reference.decoder.bias).abs().max()),
            ),
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--expansion", type=int, default=8)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--auxk", type=float, default=0.0, help="auxiliary coefficient")
    parser.add_argument("--dead-window", type=int, default=1_000_000)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-unit-norm", action="store_true", help="disable decoder unit norm")
    parser.add_argument("--activations", help="a .pt of real captured activations")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = parser.parse_args()

    report = run(args)
    print(json.dumps(report, indent=2))
    worst = report["max_relative_loss_divergence"]
    verdict = "AGREE" if worst <= args.tolerance else "DIVERGE"
    print(f"\n{verdict}: max relative loss divergence {worst:.3e} (tolerance {args.tolerance:.0e})")
    return 0 if worst <= args.tolerance else 1


if __name__ == "__main__":
    sys.exit(main())
