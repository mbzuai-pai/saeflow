"""Optimizer construction."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import nn

from saeflow._internal.errors import ConfigError

__all__ = ["OPTIMIZERS", "build_optimizer"]

#: Optimizers addressable by name from configuration files.
OPTIMIZERS: dict[str, type[torch.optim.Optimizer]] = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "sgd": torch.optim.SGD,
    "rmsprop": torch.optim.RMSprop,
}


def build_optimizer(
    params: Iterable[nn.Parameter] | nn.Module,
    spec: str | Mapping[str, Any] | torch.optim.Optimizer = "adam",
    *,
    lr: float = 3e-4,
    **defaults: Any,
) -> torch.optim.Optimizer:
    """Build an optimizer from a name or specification mapping.

    Parameters
    ----------
    params
        Parameters to optimize, or a module whose parameters are used.
    spec
        An existing optimizer (returned unchanged), a registered name, or a
        mapping with a ``"name"`` key plus constructor arguments.
    lr
        Learning rate, used when the spec does not supply one. The trainer
        overrides this every step from its schedule, so it mainly matters as a
        sane starting value.
    **defaults
        Additional constructor defaults, for example ``betas`` or
        ``weight_decay``.

    Returns
    -------
    torch.optim.Optimizer
        The constructed optimizer.

    Examples
    --------
    >>> import torch
    >>> linear = torch.nn.Linear(2, 2)
    >>> build_optimizer(linear, {"name": "adamw", "weight_decay": 0.01}, lr=1e-3)
    ... # doctest: +ELLIPSIS
    AdamW (...)
    """
    if isinstance(spec, torch.optim.Optimizer):
        return spec
    parameters = list(params.parameters()) if isinstance(params, nn.Module) else list(params)
    if not parameters:
        raise ConfigError("cannot build an optimizer over an empty parameter list")

    kwargs: dict[str, Any] = dict(defaults)
    if isinstance(spec, str):
        name = spec
    else:
        kwargs.update({k: v for k, v in spec.items() if k not in ("name", "type")})
        raw = spec.get("name") or spec.get("type")
        if raw is None:
            raise ConfigError(f"optimizer spec {spec!r} needs a 'name' key")
        name = str(raw)

    key = name.lower()
    if key not in OPTIMIZERS:
        raise ConfigError(f"unknown optimizer {name!r}; expected one of {sorted(OPTIMIZERS)}")
    kwargs.setdefault("lr", lr)
    if key in ("adam", "adamw"):
        kwargs.setdefault("betas", (0.9, 0.999))
        kwargs.setdefault("eps", 1e-8)
    return OPTIMIZERS[key](parameters, **kwargs)
