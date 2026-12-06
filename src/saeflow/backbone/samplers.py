"""Timestep samplers for diffusion backbones.

Which timesteps a diffusion model is probed at determines what the resulting
features mean: early timesteps carry layout and composition, late timesteps
carry texture. Sampling is therefore an explicit, seeded, checkpointable part
of the activation pipeline rather than an implementation detail.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor

from saeflow._internal.errors import ConfigError
from saeflow._internal.registry import Registry

__all__ = [
    "TIMESTEP_SAMPLERS",
    "CustomTimestepSampler",
    "LogitNormalTimestepSampler",
    "TimestepSampler",
    "UniformTimestepSampler",
    "build_timestep_sampler",
]

TIMESTEP_SAMPLERS: Registry[type[TimestepSampler]] = Registry("timestep sampler")


class TimestepSampler(ABC):
    """Base class for timestep samplers.

    Parameters
    ----------
    num_train_timesteps
        Size of the discrete timestep grid, matching the diffusion scheduler.
    seed
        Seed for the sampler's private generator. Keeping the generator private
        means timestep sampling never perturbs the global RNG stream, so
        toggling a sampler does not change model initialisation.
    """

    def __init__(self, num_train_timesteps: int = 1000, *, seed: int = 0) -> None:
        if num_train_timesteps < 1:
            raise ConfigError(f"num_train_timesteps must be >= 1, got {num_train_timesteps}")
        self.num_train_timesteps = num_train_timesteps
        self.seed = seed
        self._generator = torch.Generator().manual_seed(seed)
        self._calls = 0

    @abstractmethod
    def _sample_unit(self, n: int) -> Tensor:
        """Sample ``n`` values in ``[0, 1)``."""

    def sample(self, n: int, *, device: torch.device | str = "cpu") -> Tensor:
        """Draw ``n`` timesteps.

        Parameters
        ----------
        n
            Number of samples (usually the batch size).
        device
            Device of the returned tensor.

        Returns
        -------
        torch.Tensor
            Long tensor of shape ``(n,)`` with values in
            ``[0, num_train_timesteps)``.
        """
        unit = self._sample_unit(n).clamp_(0.0, 1.0 - 1e-6)
        self._calls += 1
        steps = (unit * self.num_train_timesteps).long()
        return steps.to(device)

    def state_dict(self) -> dict[str, Any]:
        """Return a checkpointable snapshot of the sampler's RNG."""
        return {
            "seed": self.seed,
            "calls": self._calls,
            "generator": self._generator.get_state(),
            "num_train_timesteps": self.num_train_timesteps,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a snapshot produced by :meth:`state_dict`."""
        self.seed = int(state.get("seed", self.seed))
        self._calls = int(state.get("calls", 0))
        self.num_train_timesteps = int(state.get("num_train_timesteps", self.num_train_timesteps))
        if "generator" in state:
            self._generator.set_state(torch.as_tensor(state["generator"], dtype=torch.uint8))

    def __repr__(self) -> str:
        return f"{type(self).__name__}(num_train_timesteps={self.num_train_timesteps})"


@TIMESTEP_SAMPLERS.register("uniform")
class UniformTimestepSampler(TimestepSampler):
    """Sample timesteps uniformly over the full schedule.

    Parameters
    ----------
    num_train_timesteps
        Size of the timestep grid.
    low
        Lower bound as a fraction of the schedule, in ``[0, 1)``.
    high
        Upper bound as a fraction of the schedule, in ``(low, 1]``.
    seed
        Seed for the private generator.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        *,
        low: float = 0.0,
        high: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__(num_train_timesteps, seed=seed)
        if not 0.0 <= low < high <= 1.0:
            raise ConfigError(f"require 0 <= low < high <= 1, got low={low}, high={high}")
        self.low = low
        self.high = high

    def _sample_unit(self, n: int) -> Tensor:
        raw = torch.rand(n, generator=self._generator)
        return self.low + raw * (self.high - self.low)


@TIMESTEP_SAMPLERS.register("logit_normal")
class LogitNormalTimestepSampler(TimestepSampler):
    """Sample timesteps from a logit-normal distribution.

    Concentrates samples in the middle of the schedule, matching the training
    distribution used by rectified-flow models such as SD3, so that captured
    activations reflect the timesteps the model was actually optimised for.

    Parameters
    ----------
    num_train_timesteps
        Size of the timestep grid.
    mean
        Mean of the underlying normal, in logit space.
    std
        Standard deviation of the underlying normal.
    seed
        Seed for the private generator.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        *,
        mean: float = 0.0,
        std: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__(num_train_timesteps, seed=seed)
        if std <= 0:
            raise ConfigError(f"std must be positive, got {std}")
        self.mean = mean
        self.std = std

    def _sample_unit(self, n: int) -> Tensor:
        normal = torch.randn(n, generator=self._generator) * self.std + self.mean
        return torch.sigmoid(normal)


@TIMESTEP_SAMPLERS.register("custom")
class CustomTimestepSampler(TimestepSampler):
    """Delegate sampling to a user-supplied function.

    Parameters
    ----------
    fn
        Callable ``(n, generator) -> Tensor`` returning ``n`` values in
        ``[0, 1)``.
    num_train_timesteps
        Size of the timestep grid.
    seed
        Seed for the private generator handed to ``fn``.

    Examples
    --------
    >>> sampler = CustomTimestepSampler(lambda n, g: torch.full((n,), 0.5))
    >>> sampler.sample(3).tolist()
    [500, 500, 500]
    """

    def __init__(
        self,
        fn: Callable[[int, torch.Generator], Tensor],
        num_train_timesteps: int = 1000,
        *,
        seed: int = 0,
    ) -> None:
        super().__init__(num_train_timesteps, seed=seed)
        self.fn = fn

    def _sample_unit(self, n: int) -> Tensor:
        out = self.fn(n, self._generator)
        if not isinstance(out, Tensor) or out.shape != (n,):
            raise ConfigError(
                f"custom timestep function must return a tensor of shape ({n},), got "
                f"{getattr(out, 'shape', type(out).__name__)}"
            )
        return out.float()


def build_timestep_sampler(
    spec: TimestepSampler | str | Mapping[str, Any] | None,
    *,
    num_train_timesteps: int = 1000,
    seed: int = 0,
) -> TimestepSampler:
    """Build a timestep sampler from a configuration value.

    Parameters
    ----------
    spec
        An existing sampler, a registered name, a mapping with a ``"name"``
        key, or ``None`` for a uniform sampler.
    num_train_timesteps
        Default grid size when the spec does not give one.
    seed
        Default seed when the spec does not give one.

    Returns
    -------
    TimestepSampler
        The constructed sampler.
    """
    if isinstance(spec, TimestepSampler):
        return spec
    if spec is None:
        return UniformTimestepSampler(num_train_timesteps, seed=seed)
    if isinstance(spec, str):
        return TIMESTEP_SAMPLERS.get(spec)(num_train_timesteps, seed=seed)
    kwargs = dict(spec)
    name = kwargs.pop("name", None) or kwargs.pop("type", None)
    if name is None:
        raise ConfigError(f"timestep sampler spec {spec!r} needs a 'name' key")
    kwargs.setdefault("num_train_timesteps", num_train_timesteps)
    kwargs.setdefault("seed", seed)
    return TIMESTEP_SAMPLERS.get(str(name))(**kwargs)
