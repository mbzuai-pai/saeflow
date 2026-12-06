"""Backbone adapter for diffusion transformers.

Unlike a language model, a diffusion transformer has no single canonical
activation for a given input: the activation depends on the timestep and on the
noise draw. :class:`DiTBackbone` makes both explicit and reproducible, and
records them on every batch so that timestep-conditional analyses stay possible
downstream.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger
from saeflow._internal.typing import DeviceLike, DTypeLike
from saeflow.activation.batch import HookPoint
from saeflow.backbone.base import BaseBackbone
from saeflow.backbone.samplers import TimestepSampler, build_timestep_sampler
from saeflow.backbone.stacks import block_hook_points, find_stack

__all__ = ["DiTBackbone", "find_block_stack"]

_log = get_logger(__name__)

#: Attribute paths that hold the transformer block list in common DiT variants.
_BLOCK_STACK_PATHS: tuple[str, ...] = (
    "transformer_blocks",  # diffusers DiT / PixArt / SD3 / Flux
    "blocks",  # facebookresearch DiT, SiT
    "joint_transformer_blocks",
    "single_transformer_blocks",
    "transformer.transformer_blocks",
)


def find_block_stack(model: nn.Module, stack: str | None = None) -> str:
    """Locate the transformer block list of a diffusion transformer.

    Parameters
    ----------
    model
        The model to inspect.
    stack
        Substring selecting among several candidates. A Flux-style model has
        both ``transformer_blocks`` and ``single_transformer_blocks``, and this
        used to pick the first silently.

    Returns
    -------
    str
        Dotted path to the ``nn.ModuleList`` holding the transformer blocks.

    Raises
    ------
    HookError
        If no block stack is found, or if ``stack`` matches none or several.
    """
    return find_stack(model, _BLOCK_STACK_PATHS, stack=stack, kind="block")


class _CosineNoiseSchedule:
    """A self-contained cosine noise schedule.

    Used when no external scheduler is supplied so that :class:`DiTBackbone`
    works without ``diffusers`` installed. Follows Nichol & Dhariwal (2021).
    """

    def __init__(self, num_train_timesteps: int = 1000, s: float = 0.008) -> None:
        steps = torch.arange(num_train_timesteps + 1, dtype=torch.float64)
        t = steps / num_train_timesteps
        alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        self.alphas_cumprod = alphas_cumprod[:-1].float()

    def add_noise(self, latents: Tensor, noise: Tensor, timesteps: Tensor) -> Tensor:
        """Return ``sqrt(a_bar) * latents + sqrt(1 - a_bar) * noise``."""
        alphas = self.alphas_cumprod.to(latents.device)[timesteps]
        shape = (-1,) + (1,) * (latents.ndim - 1)
        sqrt_alpha = alphas.sqrt().reshape(shape).to(latents.dtype)
        sqrt_one_minus = (1.0 - alphas).sqrt().reshape(shape).to(latents.dtype)
        return sqrt_alpha * latents + sqrt_one_minus * noise


class DiTBackbone(BaseBackbone):
    """Adapter for diffusion transformers.

    Each forward pass draws a timestep per sample, adds the corresponding
    amount of noise to the input latents, and runs the transformer. Timestep
    and noise draws come from private generators, so activation sampling is
    reproducible and does not perturb the SAE's own RNG stream.

    Parameters
    ----------
    model
        The diffusion transformer.
    hook_points
        Explicit taps. Mutually exclusive with ``blocks``.
    blocks
        Block indices to tap, using the auto-detected block list. Negative
        indices count from the end.
    hook_prefix
        Name prefix for auto-generated hooks.
    timestep_sampler
        Sampler, registered name, or spec mapping. Defaults to uniform.
    num_train_timesteps
        Size of the timestep grid.
    noise_scheduler
        Object exposing ``add_noise(latents, noise, timesteps)``, such as a
        ``diffusers`` scheduler. Defaults to a built-in cosine schedule.
    latent_key
        Batch key holding the clean latents.
    conditioning_keys
        Batch keys forwarded to the model as conditioning.
    hidden_states_arg
        Name of the model's latent argument (``"hidden_states"`` for
        ``diffusers``, ``"x"`` for the reference DiT implementation).
    timestep_arg
        Name of the model's timestep argument.
    call_fn
        Full override of the model call: ``(model, noisy, timesteps, batch) -> Any``.
    add_noise
        Set to ``False`` when the data source already provides noised latents.
    patch_size
        Patch size used to derive ``ActivationBatch.spatial_shape``.
    seed
        Seed for the private noise generator.
    device, dtype, freeze
        See :class:`~saeflow.backbone.base.BaseBackbone`.
    """

    default_hook_prefix = "block"

    def __init__(
        self,
        model: nn.Module,
        *,
        hook_points: Sequence[HookPoint | str] | None = None,
        blocks: Sequence[int] | None = None,
        hook_prefix: str | None = None,
        timestep_sampler: TimestepSampler | str | Mapping[str, Any] | None = None,
        num_train_timesteps: int = 1000,
        noise_scheduler: Any | None = None,
        latent_key: str = "latents",
        conditioning_keys: Sequence[str] = (
            "encoder_hidden_states",
            "class_labels",
            "pooled_projections",
            "y",
        ),
        hidden_states_arg: str = "hidden_states",
        timestep_arg: str = "timestep",
        call_fn: Callable[[nn.Module, Tensor, Tensor, Any], Any] | None = None,
        add_noise: bool = True,
        patch_size: int | None = None,
        seed: int = 0,
        device: DeviceLike | None = None,
        dtype: DTypeLike | None = None,
        freeze: bool = True,
    ) -> None:
        if (hook_points is None) == (blocks is None):
            raise ConfigError("provide exactly one of 'hook_points' or 'blocks'")
        if blocks is not None:
            hook_points = block_hook_points(
                model,
                blocks,
                stack_path=find_block_stack(model),
                prefix=hook_prefix or self.default_hook_prefix,
            )

        super().__init__(model, hook_points or [], device=device, dtype=dtype, freeze=freeze)
        self.timestep_sampler = build_timestep_sampler(
            timestep_sampler, num_train_timesteps=num_train_timesteps, seed=seed
        )
        self.noise_scheduler = noise_scheduler or _CosineNoiseSchedule(num_train_timesteps)
        self.latent_key = latent_key
        self.conditioning_keys = tuple(conditioning_keys)
        self.hidden_states_arg = hidden_states_arg
        self.timestep_arg = timestep_arg
        self.call_fn = call_fn
        self.add_noise = add_noise
        self.patch_size = patch_size
        self._noise_generator = torch.Generator().manual_seed(seed + 1)
        self._last_timesteps: Tensor | None = None
        self._last_spatial_shape: tuple[int, int] | None = None

    # -- helpers -----------------------------------------------------------

    def _latents(self, batch: Any) -> Tensor:
        if isinstance(batch, Tensor):
            return batch
        if isinstance(batch, Mapping):
            for key in (self.latent_key, "inputs", "pixel_values", "x"):
                value = batch.get(key)
                if isinstance(value, Tensor):
                    return value
            raise ConfigError(
                f"batch has no latent tensor under {self.latent_key!r}; keys are {sorted(batch)}"
            )
        raise ConfigError(f"DiTBackbone expects a tensor or mapping, got {type(batch).__name__}")

    def _spatial_shape(self, latents: Tensor) -> tuple[int, int] | None:
        if latents.ndim != 4:
            return None
        height, width = int(latents.shape[-2]), int(latents.shape[-1])
        if self.patch_size:
            return (height // self.patch_size, width // self.patch_size)
        return (height, width)

    # -- backbone contract -------------------------------------------------

    def run_model(self, batch: Any) -> Any:
        """Noise the latents at a sampled timestep and run the transformer."""
        latents = self._latents(batch).to(self.device)
        n = latents.shape[0]

        if isinstance(batch, Mapping) and isinstance(batch.get("timesteps"), Tensor):
            timesteps = batch["timesteps"].to(self.device).long()
        else:
            timesteps = self.timestep_sampler.sample(n, device=self.device)

        if self.add_noise:
            noise = torch.randn(
                latents.shape,
                generator=self._noise_generator,
                dtype=torch.float32,
            ).to(device=latents.device, dtype=latents.dtype)
            noisy = self.noise_scheduler.add_noise(latents, noise, timesteps.cpu())
            noisy = noisy.to(latents.device)
        else:
            noisy = latents

        self._last_timesteps = timesteps
        self._last_spatial_shape = self._spatial_shape(latents)

        if self.call_fn is not None:
            return self.call_fn(self.model, noisy, timesteps, batch)

        kwargs: dict[str, Any] = {self.timestep_arg: timesteps}
        if isinstance(batch, Mapping):
            for key in self.conditioning_keys:
                value = batch.get(key)
                if value is not None:
                    kwargs[key] = value.to(self.device) if isinstance(value, Tensor) else value
        try:
            return self.model(**{self.hidden_states_arg: noisy}, **kwargs)
        except TypeError as exc:
            raise ConfigError(
                f"could not call {type(self.model).__name__} with "
                f"{self.hidden_states_arg!r} and {self.timestep_arg!r}: {exc}. "
                "Set hidden_states_arg/timestep_arg, or pass call_fn=... for full control."
            ) from exc

    def extract_provenance(self, batch: Any) -> dict[str, Any]:
        """Attach sampled timesteps, sample ids, and the patch-grid shape."""
        provenance = super().extract_provenance(batch)
        if self._last_timesteps is not None:
            provenance["timesteps"] = self._last_timesteps
        if self._last_spatial_shape is not None:
            provenance["spatial_shape"] = self._last_spatial_shape
        provenance.pop("token_ids", None)
        provenance.pop("attention_mask", None)
        return provenance

    # -- state -------------------------------------------------------------

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Return the module state plus the sampler and noise RNG state."""
        state = dict(super().state_dict(*args, **kwargs))
        state["_saeflow_timestep_sampler"] = self.timestep_sampler.state_dict()
        state["_saeflow_noise_generator"] = self._noise_generator.get_state()
        return state

    def load_state_dict(self, state_dict: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        """Restore the module state plus the sampler and noise RNG state."""
        state = dict(state_dict)
        sampler_state = state.pop("_saeflow_timestep_sampler", None)
        noise_state = state.pop("_saeflow_noise_generator", None)
        result = super().load_state_dict(state, *args, **kwargs)
        if sampler_state is not None:
            self.timestep_sampler.load_state_dict(sampler_state)
        if noise_state is not None:
            self._noise_generator.set_state(torch.as_tensor(noise_state, dtype=torch.uint8))
        return result
