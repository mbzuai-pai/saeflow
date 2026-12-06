"""Downstream evaluation: what the model loses when the SAE stands in.

Reconstruction error says how close the autoencoder gets in activation space.
It does not say whether the difference *matters* to the model, and the two come
apart routinely -- a dictionary can shave a few percent off MSE while destroying
the feature the next layer actually reads.

Loss recovered answers the question directly. Run the backbone three ways at the
tapped layer -- untouched, with the reconstruction spliced in, and with the
activation ablated -- and ask how much of the ablation's damage the
reconstruction repairs:

``recovered = (loss_ablated - loss_reconstructed) / (loss_ablated - loss_clean)``

1.0 means the model cannot tell the difference. 0.0 means the reconstruction is
worth no more than deleting the layer's output.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger
from saeflow.activation.intervention import Edit, mean_ablate
from saeflow.evaluation.evaluator import EvalContext, Evaluator

__all__ = ["LossRecoveredEvaluator", "causal_lm_cross_entropy"]

#: A loss takes the model's raw output and the input batch, and returns a scalar.
LossFn = Callable[[Any, Any], Tensor]


def causal_lm_cross_entropy(output: Any, batch: Any) -> Tensor:
    """Next-token cross entropy for a Hugging Face-style causal LM.

    Parameters
    ----------
    output
        The model's return value; either an object with ``.logits`` or a raw
        logits tensor of shape ``(batch, tokens, vocab)``.
    batch
        The input batch; must expose ``input_ids``.

    Returns
    -------
    torch.Tensor
        Mean cross entropy over predicted positions.
    """
    logits = getattr(output, "logits", output)
    if not isinstance(logits, Tensor):
        raise ConfigError(
            f"expected logits on the model output, got {type(output).__name__}; "
            "pass loss_fn=... for models with a different output shape"
        )
    ids = batch["input_ids"] if isinstance(batch, Mapping) else batch
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
        ids[:, 1:].reshape(-1).to(logits.device),
    )


_log = get_logger(__name__)


class LossRecoveredEvaluator(Evaluator):
    """Measure how much of the model's behaviour the reconstruction preserves.

    Parameters
    ----------
    batches
        Model input batches, in whatever form the backbone's ``run_model``
        accepts. A handful is enough; this runs the backbone three times per
        batch, so it is the most expensive evaluator in the suite.
    loss_fn
        ``(model_output, batch) -> scalar``. Defaults to
        :func:`causal_lm_cross_entropy`.
    baseline
        The ablation the reconstruction is scored against. Defaults to
        :func:`~saeflow.activation.intervention.mean_ablate`, which asks "what
        if this layer carried no input-dependent information". Zero-ablation
        overstates importance because zero is off-distribution.
    name, every, at_start, at_end
        See :class:`~saeflow.evaluation.evaluator.Evaluator`.

    Notes
    -----
    The reconstruction is mapped back out of the trainer's transform space
    before being spliced in (see
    :meth:`~saeflow.activation.transform.ActivationTransform.invert_values`).
    Without that the model would receive activations at the wrong scale and the
    score would be meaningless.

    Examples
    --------
    >>> evaluator = LossRecoveredEvaluator(batches, every=5000)  # doctest: +SKIP
    >>> trainer = sf.SAETrainer(..., evaluators=[evaluator])     # doctest: +SKIP
    """

    def __init__(
        self,
        batches: Sequence[Any],
        *,
        loss_fn: LossFn | None = None,
        baseline: Edit = mean_ablate,
        name: str = "loss_recovered",
        every: int | None = None,
        at_start: bool = False,
        at_end: bool = True,
    ) -> None:
        super().__init__(
            name, every=every, at_start=at_start, at_end=at_end, requires_backbone=True
        )
        if not batches:
            raise ConfigError("LossRecoveredEvaluator needs at least one input batch")
        self.batches = list(batches)
        self._warned_no_damage = False
        self.loss_fn = loss_fn or causal_lm_cross_entropy
        self.baseline = baseline

    def _reconstruct(self, ctx: EvalContext) -> Edit:
        """Build the edit that swaps an activation for its reconstruction."""

        def edit(activation: Tensor) -> Tensor:
            width = activation.shape[-1]
            rows = activation.reshape(-1, width)
            values = rows.to(ctx.sae.W_dec.dtype)
            if ctx.transform is not None:
                values = ctx.transform.apply_values(values)
            reconstruction = ctx.sae(values).reconstruction
            if ctx.transform is not None:
                reconstruction = ctx.transform.invert_values(reconstruction)
            return reconstruction.reshape(activation.shape).to(activation.dtype)

        return edit

    @torch.no_grad()
    def evaluate(self, ctx: EvalContext) -> dict[str, float]:
        """Return the recovered fraction and the three losses behind it.

        Runs the backbone three times per batch under :func:`torch.no_grad`,
        independently of the caller: the reconstruction carries the
        autoencoder's graph, and building it three times over would cost more
        memory than the evaluation itself.
        """
        backbone = ctx.backbone
        if backbone is None:  # pragma: no cover - guarded by requires_backbone
            return {}
        if not ctx.hook_name:
            raise ConfigError("LossRecoveredEvaluator needs EvalContext.hook_name")

        reconstruct = self._reconstruct(ctx)
        clean, reconstructed, ablated = 0.0, 0.0, 0.0

        for batch in self.batches:
            clean += float(self.loss_fn(backbone.run_model(batch), batch))
            with backbone.intervene({ctx.hook_name: reconstruct}):
                reconstructed += float(self.loss_fn(backbone.run_model(batch), batch))
            with backbone.intervene({ctx.hook_name: self.baseline}):
                ablated += float(self.loss_fn(backbone.run_model(batch), batch))

        n = len(self.batches)
        clean, reconstructed, ablated = clean / n, reconstructed / n, ablated / n
        damage = ablated - clean
        # The ratio only means anything when ablating the layer actually hurt.
        # `abs(damage)` was the wrong test: it catches a denominator of zero and
        # lets a *negative* one through, and then the ratio is not merely noisy
        # but sign-inverted -- a run where ablation improved the loss reported a
        # confident-looking "0.22 recovered". That happens for real: an
        # evaluation batch the model handles badly, or a layer this input does
        # not route through.
        if damage <= 1e-9:
            if not self._warned_no_damage:
                self._warned_no_damage = True
                _log.warning(
                    "%s: ablating %r did not increase the loss (clean=%.4f, ablated=%.4f), so "
                    "there is no damage for the reconstruction to repair and the ratio is "
                    "undefined. Reporting NaN. Read loss_clean, loss_reconstructed and "
                    "loss_ablated directly, and check the evaluation batches are text the "
                    "model handles well.",
                    self.name,
                    ctx.hook_name,
                    clean,
                    ablated,
                )
            recovered = float("nan")
        else:
            recovered = (ablated - reconstructed) / damage
        return {
            self.name: recovered,
            "loss_clean": clean,
            "loss_reconstructed": reconstructed,
            "loss_ablated": ablated,
            "loss_delta": reconstructed - clean,
        }
