"""Built-in sparse autoencoder architectures.

Three variants cover the great majority of current practice: a ReLU
autoencoder trained with an explicit sparsity penalty, a per-example top-k
autoencoder that fixes ``L0`` by construction, and its batch-level relaxation
that lets the sparsity budget move between examples.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from saeflow._internal.errors import ConfigError
from saeflow._internal.typing import DeviceLike, DTypeLike
from saeflow.sae.base import SAE, SAE_REGISTRY

__all__ = ["BatchTopKSAE", "TopKSAE", "VanillaSAE"]


@SAE_REGISTRY.register("vanilla")
@SAE_REGISTRY.register("vanillasae")
class VanillaSAE(SAE):
    """ReLU sparse autoencoder.

    Sparsity is not enforced architecturally; it comes from the penalty term in
    the loss (see :class:`~saeflow.training.loss.SparsityPenalty`). This is the
    original formulation and remains the baseline every other variant is
    compared against.

    Parameters
    ----------
    d_model, d_sae, tied_init, normalize_decoder, project_decoder_grad
        See :class:`~saeflow.sae.base.SAE`.
    apply_b_dec_to_input, dtype, device
        See :class:`~saeflow.sae.base.SAE`.

    Examples
    --------
    >>> import torch
    >>> sae = VanillaSAE(d_model=8, d_sae=32)
    >>> out = sae(torch.randn(4, 8))
    >>> tuple(out.reconstruction.shape), tuple(out.features.shape)
    ((4, 8), (4, 32))
    """

    def activate(self, pre_activation: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Apply ReLU."""
        return torch.relu(pre_activation), {}


@SAE_REGISTRY.register("topk")
@SAE_REGISTRY.register("topksae")
class TopKSAE(SAE):
    """Top-k sparse autoencoder (Gao et al., 2024).

    Keeps the ``k`` largest pre-activations per row and zeroes the rest, so
    ``L0`` is exactly ``k`` and no sparsity coefficient needs tuning. The
    trade-off is that every example gets the same budget regardless of how much
    structure it contains -- see :class:`BatchTopKSAE` for the relaxation.

    Parameters
    ----------
    d_model, d_sae
        See :class:`~saeflow.sae.base.SAE`.
    k
        Number of active features per row.
    post_activation
        Nonlinearity applied to the surviving pre-activations. ``"relu"``
        (default) clamps negatives to zero; ``"identity"`` keeps them, which
        can help early in training.
    tied_init, normalize_decoder, project_decoder_grad, apply_b_dec_to_input, dtype, device
        See :class:`~saeflow.sae.base.SAE`.

    Examples
    --------
    >>> import torch
    >>> sae = TopKSAE(d_model=8, d_sae=32, k=4)
    >>> out = sae(torch.randn(5, 8))
    >>> int(out.l0)
    4
    """

    def __init__(
        self,
        d_model: int,
        d_sae: int,
        *,
        k: int = 32,
        post_activation: str = "relu",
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
        if not 1 <= k <= d_sae:
            raise ConfigError(f"k must be in [1, d_sae={d_sae}], got {k}")
        if post_activation not in ("relu", "identity"):
            raise ConfigError(
                f"post_activation must be 'relu' or 'identity', got {post_activation!r}"
            )
        self.k = int(k)
        self.post_activation = post_activation

    def activate(self, pre_activation: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Keep the ``k`` largest entries per row."""
        values, indices = torch.topk(pre_activation, self.k, dim=-1, sorted=False)
        if self.post_activation == "relu":
            values = torch.relu(values)
        features = torch.zeros_like(pre_activation).scatter_(-1, indices, values)
        return features, {"latent_indices": indices, "latent_values": values}

    def get_config(self) -> dict[str, Any]:
        """Return the constructor arguments needed to rebuild this SAE."""
        config = super().get_config()
        config.update({"k": self.k, "post_activation": self.post_activation})
        return config

    def extra_repr(self) -> str:
        """Return the key hyper-parameters for ``repr``."""
        return f"{super().extra_repr()}, k={self.k}"


@SAE_REGISTRY.register("batchtopk")
@SAE_REGISTRY.register("batchtopksae")
class BatchTopKSAE(TopKSAE):
    """Batch-level top-k sparse autoencoder (Bussmann et al., 2024).

    Keeps the ``k * n_rows`` largest pre-activations across the whole batch
    rather than ``k`` per row, so the sparsity budget flows to the examples
    that need it. Because that couples rows within a batch, evaluation uses a
    fixed threshold instead: the running mean of the smallest kept activation
    is tracked during training and used whenever the module is in eval mode.

    Parameters
    ----------
    d_model, d_sae, k, post_activation, tied_init, normalize_decoder, project_decoder_grad
        See :class:`TopKSAE`.
    apply_b_dec_to_input, dtype, device
        See :class:`~saeflow.sae.base.SAE`.
    threshold_momentum
        EMA momentum for the inference threshold.

    Examples
    --------
    >>> import torch
    >>> sae = BatchTopKSAE(d_model=8, d_sae=32, k=4)
    >>> out = sae(torch.randn(10, 8))
    >>> float(out.l0) <= 4.0
    True
    """

    threshold: Tensor

    def __init__(
        self,
        d_model: int,
        d_sae: int,
        *,
        k: int = 32,
        post_activation: str = "relu",
        threshold_momentum: float = 0.01,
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
            k=k,
            post_activation=post_activation,
            tied_init=tied_init,
            normalize_decoder=normalize_decoder,
            project_decoder_grad=project_decoder_grad,
            apply_b_dec_to_input=apply_b_dec_to_input,
            dtype=dtype,
            device=device,
        )
        self.threshold_momentum = threshold_momentum
        self.register_buffer("threshold", torch.zeros(()))

    def activate(self, pre_activation: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Keep the batch-wide top ``k * n_rows`` entries (training) or threshold (eval)."""
        n_rows = pre_activation.shape[0]
        if not self.training and bool(self.threshold > 0):
            gated = torch.relu(pre_activation) if self.post_activation == "relu" else pre_activation
            features = torch.where(
                pre_activation > self.threshold.to(pre_activation.dtype),
                gated,
                torch.zeros((), dtype=pre_activation.dtype, device=pre_activation.device),
            )
            return features, {}

        budget = min(self.k * n_rows, pre_activation.numel())
        flat = pre_activation.reshape(-1)
        values, indices = torch.topk(flat, budget, sorted=False)
        if self.post_activation == "relu":
            values = torch.relu(values)
        features = torch.zeros_like(flat).scatter_(0, indices, values).reshape_as(pre_activation)

        if self.training:
            with torch.no_grad():
                positive = values[values > 0]
                if positive.numel():
                    observed = positive.min().float()
                    if bool(self.threshold == 0):
                        self.threshold.copy_(observed)
                    else:
                        self.threshold.mul_(1 - self.threshold_momentum).add_(
                            observed, alpha=self.threshold_momentum
                        )
        return features, {"latent_indices": indices}

    @property
    def selection_is_batch_global(self) -> bool:
        """``True``: the top ``k * n_rows`` are chosen across the whole batch."""
        return True

    def get_config(self) -> dict[str, Any]:
        """Return the constructor arguments needed to rebuild this SAE."""
        config = super().get_config()
        config["threshold_momentum"] = self.threshold_momentum
        return config
