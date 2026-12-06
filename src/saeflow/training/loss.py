"""Loss functions for sparse autoencoder training.

A loss is a :class:`torch.nn.Module` taking the input activations, the SAE
output, and a :class:`LossContext`, and returning a :class:`LossOutput` whose
``terms`` are logged individually. Splitting the total into named terms is what
makes a sparsity/reconstruction trade-off legible in W&B six hours into a run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch import Tensor, nn

from saeflow._internal.errors import ConfigError
from saeflow._internal.registry import Registry
from saeflow.sae.base import SAE, SAEOutput
from saeflow.training.schedule import Schedule, build_schedule

__all__ = [
    "LOSSES",
    "AuxiliaryTopKLoss",
    "CompositeLoss",
    "Loss",
    "LossContext",
    "LossOutput",
    "ReconstructionLoss",
    "SparsityPenalty",
    "build_loss",
    "default_loss_for",
]

LOSSES: Registry[type[Loss]] = Registry("loss")


@dataclass(slots=True)
class LossContext:
    """Side information a loss term may need.

    Parameters
    ----------
    step
        Current optimizer step, used to evaluate coefficient schedules.
    sae
        The autoencoder being trained; needed by terms that read decoder norms
        or re-encode residuals.
    dead_features
        Boolean mask of shape ``(d_sae,)`` marking features that have not fired
        recently. Consumed by :class:`AuxiliaryTopKLoss`.
    dead_count
        How many entries of ``dead_features`` are set. Carried alongside the mask
        because reading it off the tensor is a host synchronisation, and the
        trainer already knows the answer from when it refreshed the mask -- every
        ``dead_check_every`` steps, not every step.
    """

    step: int = 0
    sae: SAE | None = None
    dead_features: Tensor | None = None
    dead_count: int | None = None


@dataclass(slots=True)
class LossOutput:
    """The value of a loss and its named components.

    Parameters
    ----------
    total
        The scalar that gets ``backward()`` called on it.
    terms
        Individual contributions, already multiplied by their coefficients.
    metrics
        Scalars worth logging that are not part of the objective. Tensors are
        allowed and preferred: they are converted with everything else in a
        single transfer rather than stalling the pipeline one at a time.
    """

    total: Tensor
    terms: dict[str, Tensor] = field(default_factory=dict)
    metrics: dict[str, float | Tensor] = field(default_factory=dict)

    def as_scalars(self, extra: Mapping[str, Tensor] | None = None) -> dict[str, float]:
        """Return every term and metric as plain floats for logging.

        All device tensors are stacked and moved in one go. Reading them one at
        a time costs a pipeline stall each, and with eight autoencoders sharing a
        backbone those stalls are exactly the overlap the async runtime exists to
        buy back.

        Parameters
        ----------
        extra
            Further named tensors to convert in the same transfer, so a caller
            with its own scalars does not pay for a second one.

        Returns
        -------
        dict of str to float
            Named scalars, ready for a logger.
        """
        named: dict[str, Tensor] = {"loss": self.total.detach()}
        named.update({f"loss/{k}": v.detach() for k, v in self.terms.items()})
        out: dict[str, float] = {}
        for key, value in self.metrics.items():
            if isinstance(value, Tensor):
                named[f"loss/{key}"] = value.detach()
            else:
                out[f"loss/{key}"] = float(value)
        named.update({k: v.detach() for k, v in (extra or {}).items()})
        keys = list(named)
        stacked = torch.stack([named[k].reshape(()).float() for k in keys]).tolist()
        out.update(dict(zip(keys, stacked, strict=True)))
        return out


class Loss(nn.Module):
    """Base class for SAE loss terms."""

    @property
    def is_batch_global(self) -> bool:
        """Whether this term couples the rows of a batch.

        A row-separable term gives each row the same gradient however the batch
        was split, so ``W`` replicas at batch ``B`` and one at ``W*B`` agree once
        the gradients are averaged. A term that divides by a batch aggregate --
        a mean, a variance, a total error -- does not: each replica normalises
        by its own shard, and averaging cannot undo the different denominators.

        Terms that return ``True`` make multi-GPU training *not* equivalent to
        single-GPU at the larger batch. :class:`~saeflow.SAETrainer` warns rather
        than letting the difference pass silently.
        """
        return False

    def forward(self, x: Tensor, output: SAEOutput, ctx: LossContext) -> LossOutput:
        """Compute the loss.

        Parameters
        ----------
        x
            The activations the SAE was asked to reconstruct, shape
            ``(n, d_model)``.
        output
            What the SAE returned.
        ctx
            Step count, the SAE itself, and dead-feature information.

        Returns
        -------
        LossOutput
            Total and named components.
        """
        raise NotImplementedError

    def __call__(  # pragma: no cover - typing only
        self, x: Tensor, output: SAEOutput, ctx: LossContext
    ) -> LossOutput:
        """Narrow ``nn.Module.__call__`` to the loss signature."""
        return super().__call__(x, output, ctx)


@LOSSES.register("reconstruction")
class ReconstructionLoss(Loss):
    """Reconstruction error between the input and the SAE output.

    Parameters
    ----------
    kind
        ``"mse"``
            Mean squared error per element.
        ``"sum_mse"``
            Squared error summed over ``d_model`` and averaged over rows. This
            keeps the reconstruction/sparsity balance independent of model
            width, which is what most published SAE recipes use.
        ``"normalized_mse"``
            ``sum_mse`` divided by the squared norm of the centred input, so
            the value is comparable across layers with different activation
            scales.
    coefficient
        Weight applied to the term.
    """

    def __init__(self, kind: str = "sum_mse", *, coefficient: float = 1.0) -> None:
        super().__init__()
        if kind not in ("mse", "sum_mse", "normalized_mse"):
            raise ConfigError(
                f"unknown reconstruction loss {kind!r}; expected 'mse', 'sum_mse', "
                "or 'normalized_mse'"
            )
        self.kind = kind
        self.coefficient = coefficient

    @property
    def is_batch_global(self) -> bool:
        """``normalized_mse`` divides by the batch's variance about its mean."""
        return self.kind == "normalized_mse"

    def forward(self, x: Tensor, output: SAEOutput, ctx: LossContext) -> LossOutput:
        """Compute the reconstruction term."""
        error = output.reconstruction - x
        if self.kind == "mse":
            value = error.pow(2).mean()
        elif self.kind == "sum_mse":
            value = error.pow(2).sum(dim=-1).mean()
        else:
            centered = x - x.mean(dim=0, keepdim=True)
            denom = centered.pow(2).sum(dim=-1).mean().clamp_min(1e-8)
            value = error.pow(2).sum(dim=-1).mean() / denom
        total = self.coefficient * value
        return LossOutput(total=total, terms={self.kind: total})

    def extra_repr(self) -> str:
        """Return the constructor arguments for ``repr``."""
        return f"kind={self.kind!r}, coefficient={self.coefficient}"


@LOSSES.register("sparsity")
class SparsityPenalty(Loss):
    """Norm penalty on the latent activations.

    Parameters
    ----------
    coefficient
        Weight, or a :class:`~saeflow.training.schedule.Schedule` /
        schedule spec. A linear warmup over the first few thousand steps is
        standard: applying the full penalty immediately collapses the
        dictionary before the decoder has learned anything.
    p
        Norm order. ``1`` is the usual choice; values in ``(0, 1)`` are
        sometimes used to push harder toward exact zeros.
    scale_by_decoder_norm
        Multiply each feature by its decoder row norm before taking the norm.
        This makes the penalty invariant to the encoder/decoder rescaling
        symmetry and is required when the decoder is not norm-constrained.
    epsilon
        Added inside the power for ``p < 1`` to keep the gradient finite at 0.

    Examples
    --------
    >>> penalty = SparsityPenalty(coefficient={"name": "linear", "start": 0,
    ...                                        "end": 5.0, "steps": 1000})
    >>> penalty.coefficient_at(0), penalty.coefficient_at(1000)
    (0.0, 5.0)
    """

    def __init__(
        self,
        coefficient: float | Schedule | Mapping[str, Any] = 1.0,
        *,
        p: float = 1.0,
        scale_by_decoder_norm: bool = True,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        if p <= 0:
            raise ConfigError(f"p must be positive, got {p}")
        self.schedule = build_schedule(coefficient)
        self.p = p
        self.scale_by_decoder_norm = scale_by_decoder_norm
        self.epsilon = epsilon

    def coefficient_at(self, step: int) -> float:
        """Return the penalty coefficient at ``step``."""
        return self.schedule.value(step)

    def forward(self, x: Tensor, output: SAEOutput, ctx: LossContext) -> LossOutput:
        """Compute the sparsity term."""
        coefficient = self.coefficient_at(ctx.step)
        features = output.features
        if self.scale_by_decoder_norm and ctx.sae is not None:
            features = features * ctx.sae.W_dec.norm(dim=-1)
        magnitude = features.abs()
        norm = (
            magnitude.sum(dim=-1)
            if self.p == 1.0
            else (magnitude + self.epsilon).pow(self.p).sum(dim=-1)
        )
        value = norm.mean()
        total = coefficient * value
        return LossOutput(
            total=total,
            terms={"sparsity": total},
            metrics={"sparsity_coefficient": coefficient, "sparsity_raw": value.detach()},
        )

    def extra_repr(self) -> str:
        """Return the constructor arguments for ``repr``."""
        return f"schedule={self.schedule!r}, p={self.p}"


@LOSSES.register("l0")
class L0Penalty(Loss):
    """Penalise the *number* of active features, not their magnitude.

    The companion to :class:`~saeflow.sae.jumprelu.JumpReLUSAE`. An L1 penalty
    buys sparsity by shrinking every magnitude, which is exactly what a
    JumpReLU is designed to avoid; this penalises the count directly.

    Counting is not differentiable, so the gradient comes from the same
    straight-through estimator the autoencoder's threshold uses -- and it
    reaches the threshold, not the encoder, which is where the sparsity
    decision actually lives.

    Parameters
    ----------
    coefficient
        Weight, or a :class:`~saeflow.training.schedule.Schedule` / schedule
        spec. Warming it up over the first few thousand steps is as important
        here as for L1.
    bandwidth
        STE kernel width. ``None`` takes it from the autoencoder, which is
        almost always what you want -- a mismatch silently misplaces the
        gradient.

    Notes
    -----
    Falls back to a gradient-free count when the autoencoder exposes no
    threshold, so the term still *reports* L0 for architectures that enforce
    sparsity structurally. It contributes no gradient in that case, which is
    correct: a top-k model's L0 is a constant.
    """

    def __init__(
        self,
        coefficient: float | Schedule | Mapping[str, Any] = 1.0,
        *,
        bandwidth: float | None = None,
    ) -> None:
        super().__init__()
        self.schedule = build_schedule(coefficient)
        self.bandwidth = bandwidth

    def coefficient_at(self, step: int) -> float:
        """Return the penalty coefficient at ``step``."""
        return self.schedule.value(step)

    def forward(self, x: Tensor, output: SAEOutput, ctx: LossContext) -> LossOutput:
        """Compute the L0 term."""
        from saeflow.sae.jumprelu import step as heaviside

        coefficient = self.coefficient_at(ctx.step)
        threshold = output.aux.get("threshold")
        if threshold is None or output.pre_activation is None:
            count = (output.features != 0).to(x.dtype).sum(dim=-1).mean()
        else:
            bandwidth = self.bandwidth or getattr(ctx.sae, "bandwidth", 1e-3)
            count = heaviside(output.pre_activation, threshold, bandwidth).sum(dim=-1).mean()
        total = coefficient * count
        return LossOutput(
            total=total,
            terms={"l0_penalty": total},
            metrics={"l0_coefficient": coefficient, "l0_raw": float(count.detach())},
        )

    def extra_repr(self) -> str:
        """Return the constructor arguments for ``repr``."""
        return f"schedule={self.schedule!r}, bandwidth={self.bandwidth}"


@LOSSES.register("auxk")
class AuxiliaryTopKLoss(Loss):
    """Auxiliary reconstruction loss on dead features (Gao et al., 2024).

    Asks the ``k_aux`` most-active *dead* features to reconstruct whatever the
    main pathway missed. Features that keep failing to help stay dead; features
    that can contribute get gradient again. This is what keeps a top-k
    dictionary from collapsing to a small live subset over a long run.

    Parameters
    ----------
    coefficient
        Weight of the auxiliary term. ``1/32`` is the published default.
    k_aux
        Number of dead features to activate. ``None`` uses
        ``min(d_sae // 2, 512)``.
    normalize
        Divide by the norm of the residual, making the term scale-free.
    """

    def __init__(
        self,
        coefficient: float = 1.0 / 32.0,
        *,
        k_aux: int | None = None,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.coefficient = coefficient
        self.k_aux = k_aux
        self.normalize = normalize

    @property
    def is_batch_global(self) -> bool:
        """``normalize`` divides the auxiliary error by the batch's total error."""
        return self.normalize

    def forward(self, x: Tensor, output: SAEOutput, ctx: LossContext) -> LossOutput:
        """Compute the auxiliary dead-feature term."""
        zero = x.new_zeros(())
        sae, dead = ctx.sae, ctx.dead_features
        # ctx.dead_count is the mask's population, computed when the mask was
        # last refreshed. Recomputing it here would sync the device every step.
        n_dead = ctx.dead_count if ctx.dead_count is not None else None
        if dead is not None and n_dead is None:
            n_dead = int(dead.sum())
        if sae is None or dead is None or output.pre_activation is None or not n_dead:
            return LossOutput(total=zero, terms={"auxk": zero}, metrics={"auxk_active": 0.0})

        dead = dead.to(output.pre_activation.device)
        k_aux = self.k_aux if self.k_aux is not None else min(sae.d_sae // 2, 512)
        k_aux = max(1, min(k_aux, n_dead))

        masked = output.pre_activation.masked_fill(~dead, float("-inf"))
        values, indices = torch.topk(masked, k_aux, dim=-1, sorted=False)
        values = torch.relu(torch.nan_to_num(values, neginf=0.0))
        aux_features = torch.zeros_like(output.pre_activation).scatter_(-1, indices, values)

        residual = (x - output.reconstruction).detach()
        aux_reconstruction = aux_features @ sae.W_dec
        error = (aux_reconstruction - residual).pow(2).sum(dim=-1).mean()
        if self.normalize:
            error = error / residual.pow(2).sum(dim=-1).mean().clamp_min(1e-8)

        total = self.coefficient * torch.nan_to_num(error, nan=0.0, posinf=0.0)
        return LossOutput(
            total=total,
            terms={"auxk": total},
            metrics={"auxk_active": float(k_aux), "dead_features": float(n_dead)},
        )

    def extra_repr(self) -> str:
        """Return the constructor arguments for ``repr``."""
        return f"coefficient={self.coefficient}, k_aux={self.k_aux}"


@LOSSES.register("composite")
class CompositeLoss(Loss):
    """Sum of several loss terms.

    Parameters
    ----------
    terms
        The losses to add. Term names are taken from each component's own
        output, so duplicate names across components are suffixed.

    Examples
    --------
    >>> loss = CompositeLoss([ReconstructionLoss(), SparsityPenalty(1.0)])
    >>> len(loss.terms)
    2
    """

    def __init__(self, terms: Sequence[Loss]) -> None:
        super().__init__()
        if not terms:
            raise ConfigError("CompositeLoss requires at least one term")
        self.terms = nn.ModuleList(list(terms))

    @property
    def is_batch_global(self) -> bool:
        """Whether any composed term couples the rows of a batch."""
        return any(cast(Loss, term).is_batch_global for term in self.terms)

    def forward(self, x: Tensor, output: SAEOutput, ctx: LossContext) -> LossOutput:
        """Sum every component loss."""
        total = x.new_zeros(())
        merged: dict[str, Tensor] = {}
        metrics: dict[str, float | Tensor] = {}
        for i, term in enumerate(self.terms):
            part = term(x, output, ctx)
            total = total + part.total
            for name, value in part.terms.items():
                merged[name if name not in merged else f"{name}_{i}"] = value
            metrics.update(part.metrics)
        return LossOutput(total=total, terms=merged, metrics=metrics)


def build_loss(spec: Loss | str | Mapping[str, Any] | Sequence[Any] | None) -> Loss:
    """Build a loss from a configuration value.

    Parameters
    ----------
    spec
        An existing loss, a registered name, a mapping with a ``"name"`` key,
        or a sequence of those (yielding :class:`CompositeLoss`).

    Returns
    -------
    Loss
        The constructed loss.
    """
    if isinstance(spec, Loss):
        return spec
    if spec is None:
        raise ConfigError("loss spec must not be None; use default_loss_for(sae)")
    if isinstance(spec, str):
        return LOSSES.get(spec)()
    if isinstance(spec, Mapping):
        kwargs = dict(spec)
        name = kwargs.pop("name", None) or kwargs.pop("type", None)
        if name is None:
            raise ConfigError(f"loss spec {spec!r} needs a 'name' key")
        if str(name).lower() == "composite":
            return CompositeLoss([build_loss(t) for t in kwargs.get("terms", [])])
        return LOSSES.get(str(name))(**kwargs)
    if isinstance(spec, Sequence):
        return CompositeLoss([build_loss(item) for item in spec])
    raise ConfigError(f"cannot build a loss from {spec!r}")


def default_loss_for(
    sae: SAE,
    *,
    sparsity_coefficient: float | Schedule | Mapping[str, Any] = 5.0,
    reconstruction: str = "sum_mse",
    auxk_coefficient: float = 1.0 / 32.0,
) -> Loss:
    """Return the conventional loss for an SAE architecture.

    Top-k autoencoders enforce sparsity architecturally, so they get
    reconstruction plus the auxiliary dead-feature term. ReLU autoencoders get
    reconstruction plus an explicit sparsity penalty.

    Parameters
    ----------
    sae
        The autoencoder the loss is for.
    sparsity_coefficient
        Weight of the sparsity penalty, for non-top-k architectures.
    reconstruction
        Reconstruction loss kind.
    auxk_coefficient
        Weight of the auxiliary term, for top-k architectures. Set to ``0`` to
        disable it.

    Returns
    -------
    Loss
        A composite loss appropriate to ``sae``.
    """
    # Local imports: the SAE modules import this one.
    from saeflow.sae.jumprelu import JumpReLUSAE
    from saeflow.sae.models import TopKSAE

    terms: list[Loss] = [ReconstructionLoss(reconstruction)]
    if isinstance(sae, TopKSAE):
        # Sparsity is structural; the auxiliary term is what keeps features alive.
        if auxk_coefficient:
            terms.append(AuxiliaryTopKLoss(auxk_coefficient))
    elif isinstance(sae, JumpReLUSAE):
        # L1 would shrink the magnitudes a JumpReLU exists to preserve.
        terms.append(L0Penalty(sparsity_coefficient))
    else:
        terms.append(SparsityPenalty(sparsity_coefficient))
    return CompositeLoss(terms)
