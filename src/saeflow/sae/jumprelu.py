"""JumpReLU sparse autoencoders (Rajamanoharan et al., 2024).

A JumpReLU keeps a pre-activation only when it clears a *learned* per-feature
threshold, and keeps it at full magnitude when it does:

``f(x) = x · 1[x > θ]``

That is strictly more expressive than ReLU, which cannot separate "this feature
is absent" from "this feature is weakly present": ReLU must shrink every
magnitude to buy sparsity, while a JumpReLU can be sparse *and* leave surviving
magnitudes untouched. It is what Gemma Scope trains.

The threshold is the difficulty. The indicator's derivative is zero almost
everywhere, so gradient descent gets no signal about where to put θ. Both
functions here supply a straight-through estimator: a rectangular kernel of
width ``bandwidth`` around the threshold, which is the pseudo-derivative the
paper derives from a kernel density estimate of the pre-activation
distribution.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from saeflow._internal.errors import ConfigError
from saeflow._internal.typing import DeviceLike, DTypeLike
from saeflow.sae.base import SAE, SAE_REGISTRY

__all__ = ["JumpReLUSAE", "jump_relu", "step"]


def _rectangle(x: Tensor) -> Tensor:
    """Return the indicator of ``|x| < 0.5``, the STE kernel."""
    return ((x > -0.5) & (x < 0.5)).to(x.dtype)


class _JumpReLU(torch.autograd.Function):
    """``x · 1[x > θ]`` with a straight-through gradient for ``θ``."""

    @staticmethod
    def forward(ctx: Any, pre: Tensor, threshold: Tensor, bandwidth: float) -> Tensor:
        ctx.save_for_backward(pre, threshold)
        ctx.bandwidth = bandwidth
        return pre * (pre > threshold)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, None]:
        (grad,) = grad_outputs
        pre, threshold = ctx.saved_tensors
        bandwidth = ctx.bandwidth
        # Below threshold the output is exactly zero, so no gradient flows to
        # the input; above it the output is the identity.
        grad_pre = grad * (pre > threshold).to(grad.dtype)
        # Moving θ down by dθ admits pre-activations in a band of width dθ, each
        # arriving at magnitude ≈ θ -- hence the -θ/bandwidth scale.
        grad_threshold = -(threshold / bandwidth) * _rectangle((pre - threshold) / bandwidth) * grad
        return grad_pre, grad_threshold.sum(dim=0), None


class _Step(torch.autograd.Function):
    """``1[x > θ]`` with a straight-through gradient for ``θ``.

    Used by the L0 penalty: counting active features is a sum of indicators, and
    without this the count would be a constant as far as the optimizer is
    concerned.
    """

    @staticmethod
    def forward(ctx: Any, pre: Tensor, threshold: Tensor, bandwidth: float) -> Tensor:
        ctx.save_for_backward(pre, threshold)
        ctx.bandwidth = bandwidth
        return (pre > threshold).to(pre.dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, None]:
        (grad,) = grad_outputs
        pre, threshold = ctx.saved_tensors
        bandwidth = ctx.bandwidth
        grad_threshold = -(1.0 / bandwidth) * _rectangle((pre - threshold) / bandwidth) * grad
        return torch.zeros_like(pre), grad_threshold.sum(dim=0), None


def jump_relu(pre_activation: Tensor, threshold: Tensor, bandwidth: float = 1e-3) -> Tensor:
    """Apply ``x · 1[x > θ]`` with a straight-through gradient for ``θ``.

    Parameters
    ----------
    pre_activation
        Latent pre-activations, shape ``(n, d_sae)``.
    threshold
        Per-feature thresholds, shape ``(d_sae,)``.
    bandwidth
        Width of the STE kernel.

    Returns
    -------
    torch.Tensor
        The gated activations.
    """
    return _JumpReLU.apply(pre_activation, threshold, bandwidth)  # type: ignore[no-any-return]


def step(pre_activation: Tensor, threshold: Tensor, bandwidth: float = 1e-3) -> Tensor:
    """Apply ``1[x > θ]`` with a straight-through gradient for ``θ``.

    Parameters
    ----------
    pre_activation
        Latent pre-activations, shape ``(n, d_sae)``.
    threshold
        Per-feature thresholds, shape ``(d_sae,)``.
    bandwidth
        Width of the STE kernel.

    Returns
    -------
    torch.Tensor
        A 0/1 mask with a usable gradient with respect to ``threshold``.
    """
    return _Step.apply(pre_activation, threshold, bandwidth)  # type: ignore[no-any-return]


@SAE_REGISTRY.register("jumprelu")
@SAE_REGISTRY.register("jumprelusae")
class JumpReLUSAE(SAE):
    """Sparse autoencoder with a learned per-feature activation threshold.

    Pair it with :class:`~saeflow.training.loss.L0Penalty`, not the L1
    :class:`~saeflow.training.loss.SparsityPenalty`: the point of a JumpReLU is
    that magnitudes are *not* shrunk to buy sparsity, and an L1 term would
    reintroduce exactly that pressure.

    Parameters
    ----------
    d_model, d_sae
        See :class:`~saeflow.sae.base.SAE`.
    threshold
        Initial threshold, shared by every feature. Stored as its log so it
        cannot go negative.
    bandwidth
        Width of the straight-through kernel. The sensible scale depends on the
        spread of the pre-activations, so normalise the input (see
        :class:`~saeflow.activation.transform.ScaleToUnitNorm`) and leave this
        alone unless the threshold refuses to move.
    tied_init, normalize_decoder, project_decoder_grad, apply_b_dec_to_input, dtype, device
        See :class:`~saeflow.sae.base.SAE`.

    Examples
    --------
    >>> import torch
    >>> sae = JumpReLUSAE(d_model=8, d_sae=32, threshold=0.05)
    >>> out = sae(torch.randn(16, 8))
    >>> tuple(out.reconstruction.shape)
    (16, 8)
    """

    def __init__(
        self,
        d_model: int,
        d_sae: int,
        *,
        threshold: float = 0.001,
        bandwidth: float = 1e-3,
        tied_init: bool = True,
        normalize_decoder: bool = True,
        project_decoder_grad: bool = True,
        apply_b_dec_to_input: bool = True,
        dtype: DTypeLike | None = None,
        device: DeviceLike | None = None,
    ) -> None:
        super().__init__(
            d_model,
            d_sae,
            tied_init=tied_init,
            normalize_decoder=normalize_decoder,
            project_decoder_grad=project_decoder_grad,
            apply_b_dec_to_input=apply_b_dec_to_input,
            dtype=dtype,
            device=device,
        )
        if threshold <= 0:
            raise ConfigError(f"threshold must be positive, got {threshold}")
        if bandwidth <= 0:
            raise ConfigError(f"bandwidth must be positive, got {bandwidth}")
        self.bandwidth = bandwidth
        self.log_threshold = torch.nn.Parameter(
            torch.full(
                (self.d_sae,),
                float(torch.log(torch.tensor(threshold))),
                **{
                    "dtype": self.W_dec.dtype,
                    "device": self.W_dec.device,
                },
            )
        )

    @property
    def threshold(self) -> Tensor:
        """Per-feature activation thresholds, shape ``(d_sae,)``."""
        return self.log_threshold.exp()

    def activate(self, pre_activation: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Gate each pre-activation on its own learned threshold."""
        threshold = self.threshold.to(pre_activation.dtype)
        features = jump_relu(pre_activation, threshold, self.bandwidth)
        return features, {"threshold": threshold}

    def get_config(self) -> dict[str, Any]:
        """Return the constructor arguments needed to rebuild this SAE."""
        config = super().get_config()
        config.update(
            {"threshold": float(self.threshold.detach().mean()), "bandwidth": self.bandwidth}
        )
        return config

    def extra_repr(self) -> str:
        """Return the key hyper-parameters for ``repr``."""
        return f"{super().extra_repr()}, threshold~{float(self.threshold.detach().mean()):.4g}"
