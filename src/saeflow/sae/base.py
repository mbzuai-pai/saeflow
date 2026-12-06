"""Sparse autoencoder base class and output container.

Every SAE in SAEFlow follows the same three-method contract -- ``encode``,
``decode``, ``forward`` -- mirroring the shape of ``torch.nn`` modules so that
custom autoencoders drop in without adapters. Subclasses are self-describing:
:meth:`SAE.get_config` returns everything needed to rebuild the module, which
is what makes checkpoints portable across code versions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from saeflow._internal.device import resolve_device, resolve_dtype
from saeflow._internal.errors import CheckpointError, ConfigError, require_supported_version
from saeflow._internal.registry import Registry
from saeflow._internal.typing import DeviceLike, DTypeLike

__all__ = ["SAE", "SAE_REGISTRY", "SAEOutput", "build_sae"]

SAE_REGISTRY: Registry[type[SAE]] = Registry("sae")

#: Bumped when the on-disk SAE payload layout changes incompatibly.
SAE_FORMAT_VERSION = 1


@dataclass(slots=True)
class SAEOutput:
    """What an SAE returns for one batch of activations.

    Parameters
    ----------
    reconstruction
        The reconstructed activations, shape ``(n, d_model)``.
    features
        Post-nonlinearity latent activations, shape ``(n, d_sae)``. This is the
        tensor sparsity penalties and feature statistics are computed from.
    pre_activation
        Latent pre-activations, when the SAE computes them. Needed by
        JumpReLU-style losses and useful for diagnostics.
    aux
        Extra tensors a loss or metric may need, keyed by name. Built-in SAEs
        populate ``"latent_indices"`` for top-k variants.
    """

    reconstruction: Tensor
    features: Tensor
    pre_activation: Tensor | None = None
    aux: dict[str, Tensor] = field(default_factory=dict)

    @property
    def l0(self) -> Tensor:
        """Mean number of non-zero features per row."""
        return (self.features != 0).float().sum(dim=-1).mean()

    def detach(self) -> SAEOutput:
        """Return a copy detached from the autograd graph."""
        return SAEOutput(
            reconstruction=self.reconstruction.detach(),
            features=self.features.detach(),
            pre_activation=None if self.pre_activation is None else self.pre_activation.detach(),
            aux={k: v.detach() for k, v in self.aux.items()},
        )


def _draw_rows(
    rows: int, width: int, reference: Tensor, generator: torch.Generator | None
) -> Tensor:
    """Draw ``rows`` standard-normal vectors shaped like ``reference``.

    With a generator the draw happens on CPU and is then moved, because a CPU
    generator cannot seed a CUDA draw and the point of passing one is to get the
    *same* numbers on every rank regardless of device.
    """
    if generator is None:
        return torch.randn(rows, width, device=reference.device, dtype=reference.dtype)
    drawn = torch.randn(rows, width, generator=generator, dtype=torch.float32)
    return drawn.to(device=reference.device, dtype=reference.dtype)


class SAE(nn.Module, ABC):
    """Base class for sparse autoencoders.

    Implements the parameterisation shared by the standard family -- an encoder
    matrix, a decoder matrix, and a pre-encoder bias subtracted from the input
    and added back at the output -- plus the decoder-norm bookkeeping that
    keeps sparsity penalties meaningful. Subclasses supply only the
    nonlinearity, through :meth:`activate`.

    Parameters
    ----------
    d_model
        Width of the input activations.
    d_sae
        Number of learned features. Often expressed as an expansion factor
        times ``d_model``.
    tied_init
        Initialise the encoder as the transpose of the decoder. This is the
        standard starting point and measurably speeds up early training.
    normalize_decoder
        Constrain decoder columns to unit norm. Required for an L1 penalty to
        mean anything, since otherwise the model can shrink feature magnitudes
        by inflating decoder norms.
    project_decoder_grad
        Remove the component of the decoder gradient parallel to each decoder
        row before the step, so the renormalisation that follows discards
        nothing. Ignored unless ``normalize_decoder`` is set. Turn it off to
        match an implementation that renormalises without projecting.
    apply_b_dec_to_input
        Subtract the decoder bias from the input before encoding. Follows the
        Anthropic formulation and generally improves reconstruction.
    dtype
        Parameter dtype. Defaults to ``torch.float32``.
    device
        Parameter device. ``None`` uses PyTorch's current default device,
        matching ``nn.Linear``; pass ``"cuda"`` or ``"auto"`` to place
        explicitly.

    Notes
    -----
    Subclasses that add parameters must also extend :meth:`get_config` so that
    checkpoints can rebuild them.
    """

    def __init__(
        self,
        d_model: int,
        d_sae: int,
        *,
        tied_init: bool = True,
        normalize_decoder: bool = True,
        project_decoder_grad: bool = True,
        apply_b_dec_to_input: bool = True,
        dtype: DTypeLike | None = None,
        device: DeviceLike | None = None,
    ) -> None:
        super().__init__()
        if d_model < 1 or d_sae < 1:
            raise ConfigError(f"d_model and d_sae must be positive, got {d_model}, {d_sae}")
        self.d_model = int(d_model)
        self.d_sae = int(d_sae)
        self.normalize_decoder = normalize_decoder
        self.project_decoder_grad = project_decoder_grad
        self.apply_b_dec_to_input = apply_b_dec_to_input

        # ``device=None`` follows torch convention: build on the default device
        # rather than auto-selecting an accelerator behind the caller's back.
        factory: dict[str, Any] = {"dtype": resolve_dtype(dtype)}
        if device is not None:
            factory["device"] = resolve_device(device)
        w_dec = torch.empty(self.d_sae, self.d_model, **factory)
        nn.init.kaiming_uniform_(w_dec, a=5**0.5)
        w_dec = w_dec / w_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        self.W_dec = nn.Parameter(w_dec)
        # .contiguous(), not .clone(): clone preserves the transposed strides,
        # and a non-contiguous parameter is rejected outright by NCCL/RCCL
        # collectives and is slower to matmul against.
        self.W_enc = nn.Parameter(
            w_dec.T.contiguous() if tied_init else torch.empty_like(w_dec.T).contiguous()
        )
        if not tied_init:
            nn.init.kaiming_uniform_(self.W_enc, a=5**0.5)
        self.b_enc = nn.Parameter(torch.zeros(self.d_sae, **factory))
        self.b_dec = nn.Parameter(torch.zeros(self.d_model, **factory))

    # -- subclass contract -------------------------------------------------

    @abstractmethod
    def activate(self, pre_activation: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Apply the sparsity nonlinearity.

        Parameters
        ----------
        pre_activation
            Latent pre-activations of shape ``(n, d_sae)``.

        Returns
        -------
        tuple
            ``(features, aux)`` where ``features`` has the same shape as the
            input and ``aux`` holds any extra tensors downstream code needs.
        """

    # -- core computation --------------------------------------------------

    def pre_activation(self, x: Tensor) -> Tensor:
        """Compute latent pre-activations.

        Parameters
        ----------
        x
            Input activations of shape ``(n, d_model)``.

        Returns
        -------
        torch.Tensor
            Pre-activations of shape ``(n, d_sae)``.
        """
        centered = x - self.b_dec if self.apply_b_dec_to_input else x
        return centered @ self.W_enc + self.b_enc

    def encode(self, x: Tensor) -> Tensor:
        """Encode activations into sparse features.

        Parameters
        ----------
        x
            Input activations of shape ``(n, d_model)``.

        Returns
        -------
        torch.Tensor
            Sparse features of shape ``(n, d_sae)``.
        """
        features, _ = self.activate(self.pre_activation(x))
        return features

    def decode(self, features: Tensor) -> Tensor:
        """Reconstruct activations from sparse features.

        Parameters
        ----------
        features
            Sparse features of shape ``(n, d_sae)``.

        Returns
        -------
        torch.Tensor
            Reconstruction of shape ``(n, d_model)``.
        """
        return features @ self.W_dec + self.b_dec

    def forward(self, x: Tensor) -> SAEOutput:
        """Encode and decode in one pass.

        Parameters
        ----------
        x
            Input activations of shape ``(n, d_model)``.

        Returns
        -------
        SAEOutput
            Reconstruction, features, pre-activations, and auxiliaries.
        """
        pre = self.pre_activation(x)
        features, aux = self.activate(pre)
        return SAEOutput(
            reconstruction=self.decode(features),
            features=features,
            pre_activation=pre,
            aux=aux,
        )

    def __call__(self, x: Tensor) -> SAEOutput:  # pragma: no cover
        """Narrow ``nn.Module.__call__`` to the autoencoder signature."""
        return super().__call__(x)

    # -- decoder bookkeeping ----------------------------------------------

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Rescale decoder rows to unit norm, in place.

        Called after every optimizer step when ``normalize_decoder`` is
        set. Without it, an L1 penalty is trivially gameable.
        """
        if not self.normalize_decoder:
            return
        self.W_dec.data /= self.W_dec.data.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def remove_parallel_decoder_grad_(self) -> None:
        """Project out the decoder-gradient component parallel to each row.

        Renormalising the decoder after a step silently discards part of the
        update; removing the parallel component first makes the optimizer see
        the constraint rather than fight it (Bricken et al., 2023).

        A no-op unless both ``normalize_decoder`` and ``project_decoder_grad``
        are set. They are separate choices: renormalising without projecting is
        what several published implementations do, and matching one of those is
        the only way to reproduce its numbers.
        """
        if not (self.normalize_decoder and self.project_decoder_grad):
            return
        if self.W_dec.grad is None:
            return
        unit = self.W_dec.data / self.W_dec.data.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        parallel = (self.W_dec.grad * unit).sum(dim=-1, keepdim=True) * unit
        self.W_dec.grad -= parallel

    @torch.no_grad()
    def decoder_norms(self) -> Tensor:
        """Return the L2 norm of each decoder row, shape ``(d_sae,)``."""
        return self.W_dec.data.norm(dim=-1)

    @torch.no_grad()
    def set_decoder_bias_(self, value: Tensor) -> None:
        """Set ``b_dec`` to ``value``.

        Initialising the decoder bias to the mean (or geometric median) of the
        activation distribution gives the model a head start and is standard
        practice.

        Parameters
        ----------
        value
            A tensor of shape ``(d_model,)``.
        """
        if value.shape != (self.d_model,):
            raise ConfigError(f"b_dec must have shape ({self.d_model},), got {tuple(value.shape)}")
        self.b_dec.data.copy_(value.to(self.b_dec.device, self.b_dec.dtype))

    @property
    def selection_is_batch_global(self) -> bool:
        """Whether the sparsity pattern is chosen across the batch, not per row.

        A per-row nonlinearity gives the same features whatever else is in the
        batch, so splitting a batch across replicas and averaging the gradients
        reproduces the single-process result. A batch-global selection does not:
        the rows it competes against are only the ones on the same rank.
        """
        return False

    @torch.no_grad()
    def reset_features_(
        self,
        index: Tensor,
        *,
        encoder_scale: float = 0.2,
        generator: torch.Generator | None = None,
    ) -> int:
        """Re-initialise dead features in place.

        Parameters
        ----------
        index
            Indices (or a boolean mask) of the features to reset.
        encoder_scale
            Encoder rows are initialised at this fraction of the mean norm of
            the surviving encoder rows, so revived features start small enough
            not to disrupt the existing solution.
        generator
            Source of randomness. Replicas seed the *global* RNG differently on
            purpose -- ``seed + rank``, so the ranks do not draw identical
            dropout or shuffling -- which means drawing new dictionary rows from
            it hands every replica a different model. Gradient averaging then
            averages gradients of a model that exists on no rank. Pass a
            generator seeded identically on every rank, as
            :class:`~saeflow.SAETrainer` does.

        Returns
        -------
        int
            Number of features that were reset.
        """
        if index.dtype == torch.bool:
            index = index.nonzero(as_tuple=True)[0]
        if index.numel() == 0:
            return 0
        index = index.to(self.W_dec.device)
        alive = torch.ones(self.d_sae, dtype=torch.bool, device=self.W_dec.device)
        alive[index] = False

        new_dec = _draw_rows(index.numel(), self.d_model, self.W_dec, generator)
        new_dec /= new_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.W_dec.data[index] = new_dec

        alive_norm = (
            self.W_enc.data[:, alive].norm(dim=0).mean() if bool(alive.any()) else torch.tensor(1.0)
        )
        new_enc = new_dec.T.clone()
        new_enc *= (alive_norm * encoder_scale) / new_enc.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.W_enc.data[:, index] = new_enc
        self.b_enc.data[index] = 0.0
        return int(index.numel())

    # -- serialisation -----------------------------------------------------

    def get_config(self) -> dict[str, Any]:
        """Return the constructor arguments needed to rebuild this SAE.

        Returns
        -------
        dict
            A JSON-serialisable mapping including the registered class name
            under ``"class"``.
        """
        return {
            # The registered name, not the class name: they need not match, and
            # only the registered one can be looked up again.
            "class": getattr(type(self), "__saeflow_name__", type(self).__name__),
            "d_model": self.d_model,
            "d_sae": self.d_sae,
            "normalize_decoder": self.normalize_decoder,
            "project_decoder_grad": self.project_decoder_grad,
            "apply_b_dec_to_input": self.apply_b_dec_to_input,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any], **overrides: Any) -> SAE:
        """Rebuild an SAE from a :meth:`get_config` payload.

        Parameters
        ----------
        config
            The saved configuration.
        **overrides
            Constructor arguments to override, typically ``device`` or
            ``dtype``.

        Returns
        -------
        SAE
            A freshly constructed (untrained) SAE.
        """
        kwargs = {k: v for k, v in config.items() if k != "class"}
        kwargs.update(overrides)
        name = config.get("class")
        target = SAE_REGISTRY.get(str(name)) if name and str(name) in SAE_REGISTRY else cls
        if target is SAE:
            raise ConfigError(
                f"cannot rebuild an SAE from config with class={name!r}: no such name in the "
                f"registry, which knows {SAE_REGISTRY.names()}. A custom architecture must be "
                "registered with @SAE_REGISTRY.register(...) before its checkpoint can be "
                "loaded, and the module defining it must be imported first."
            )
        return target(**kwargs)  # type: ignore[abstract]

    def save_pretrained(self, path: str | Path) -> Path:
        """Write weights and config to a single ``.pt`` file.

        Parameters
        ----------
        path
            Destination file, or a directory in which ``sae.pt`` is written.

        Returns
        -------
        pathlib.Path
            The written file.
        """
        target = Path(path)
        if target.suffix == "":
            target.mkdir(parents=True, exist_ok=True)
            target = target / "sae.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": SAE_FORMAT_VERSION,
                "config": self.get_config(),
                "state_dict": self.state_dict(),
            },
            target,
        )
        return target

    @staticmethod
    def load_pretrained(
        path: str | Path,
        *,
        device: DeviceLike | None = None,
        dtype: DTypeLike | None = None,
    ) -> SAE:
        """Load an SAE written by :meth:`save_pretrained`.

        Parameters
        ----------
        path
            The ``.pt`` file, or a directory containing ``sae.pt``.
        device
            Device to build the SAE on.
        dtype
            Dtype to build the SAE with.

        Returns
        -------
        SAE
            The restored autoencoder.

        Raises
        ------
        CheckpointError
            If the file is missing or was written by an incompatible version.
        """
        target = Path(path)
        if target.is_dir():
            target = target / "sae.pt"
        if not target.exists():
            raise CheckpointError(f"no SAE checkpoint at {target}")
        payload = torch.load(target, map_location="cpu", weights_only=False)
        require_supported_version(
            int(payload.get("format_version", 0)), SAE_FORMAT_VERSION, what="SAE", source=target
        )
        overrides: dict[str, Any] = {}
        if device is not None:
            overrides["device"] = device
        if dtype is not None:
            overrides["dtype"] = dtype
        sae = SAE.from_config(payload["config"], **overrides)
        sae.load_state_dict(payload["state_dict"])
        return sae

    def extra_repr(self) -> str:
        """Return the key hyper-parameters for ``repr``."""
        return (
            f"d_model={self.d_model}, d_sae={self.d_sae}, "
            f"normalize_decoder={self.normalize_decoder}"
        )


def build_sae(spec: SAE | Mapping[str, Any], **defaults: Any) -> SAE:
    """Build an SAE from a configuration mapping.

    Parameters
    ----------
    spec
        Either an existing SAE (returned unchanged) or a mapping with a
        ``"class"`` (or ``"name"``) key naming a registered SAE plus its
        constructor arguments.
    **defaults
        Values used when the spec does not provide them, typically ``d_model``,
        ``device``, and ``dtype``.

    Returns
    -------
    SAE
        The constructed autoencoder.

    Examples
    --------
    >>> sae = build_sae({"class": "TopKSAE", "d_sae": 64, "k": 8}, d_model=16)
    >>> sae.d_sae
    64
    """
    if isinstance(spec, SAE):
        return spec
    kwargs = dict(spec)
    name = kwargs.pop("class", None) or kwargs.pop("name", None) or kwargs.pop("type", None)
    if name is None:
        raise ConfigError(f"SAE spec {spec!r} needs a 'class' key naming a registered SAE")
    if "expansion_factor" in kwargs and "d_sae" not in kwargs:
        d_model = kwargs.get("d_model", defaults.get("d_model"))
        if d_model is None:
            raise ConfigError("expansion_factor requires a known d_model")
        kwargs["d_sae"] = int(d_model * kwargs.pop("expansion_factor"))
    else:
        kwargs.pop("expansion_factor", None)
    for key, value in defaults.items():
        kwargs.setdefault(key, value)
    return SAE_REGISTRY.get(str(name))(**kwargs)
