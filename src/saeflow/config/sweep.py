"""Sweep expansion.

A sweep is a base configuration plus a set of overrides per axis. Expanding it
produces ordinary :class:`~saeflow.config.schema.RunConfig` objects, so a sweep
member is exactly a normal run -- there is no separate "sweep mode" code path
that could drift from the single-run one.

Two shapes of sweep are supported, and they compose:

``grid``
    The Cartesian product of per-key value lists.
``trials``
    An explicit list of override sets, for hand-picked combinations.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from saeflow._internal.errors import ConfigError
from saeflow.config.io import parse_override, set_path
from saeflow.config.schema import RunConfig

__all__ = ["SweepSpec", "expand_sweep", "load_sweep"]


@dataclass
class SweepSpec:
    """A sweep definition.

    Parameters
    ----------
    base
        The base configuration, as a nested mapping.
    grid
        Mapping from dotted key to the list of values to try.
    trials
        Explicit override sets, each a mapping from dotted key to value.
    strategy
        ``"grid"`` for the full product, or ``"random"`` to sample from it.
    num_samples
        Number of samples for the random strategy.
    seed
        Seed for random sampling.
    name_template
        Template for member run names. ``{base}`` is the base run name,
        ``{index}`` the member index, and ``{hash}`` a short digest of the
        overrides.
    """

    base: dict[str, Any]
    grid: dict[str, list[Any]] = field(default_factory=dict)
    trials: list[dict[str, Any]] = field(default_factory=list)
    strategy: str = "grid"
    num_samples: int = 8
    seed: int = 0
    name_template: str = "{base}-{index:03d}"

    def __post_init__(self) -> None:
        if self.strategy not in ("grid", "random"):
            raise ConfigError(f"sweep strategy must be 'grid' or 'random', got {self.strategy!r}")
        if not self.grid and not self.trials:
            raise ConfigError("a sweep needs a non-empty 'grid' or 'trials' section")

    def combinations(self) -> list[dict[str, Any]]:
        """Return the override sets this sweep expands to.

        Returns
        -------
        list of dict
            One mapping of dotted key to value per member.
        """
        members: list[dict[str, Any]] = []
        if self.grid:
            keys = list(self.grid)
            products = list(itertools.product(*(self.grid[k] for k in keys)))
            if self.strategy == "random" and len(products) > self.num_samples:
                rng = random.Random(self.seed)
                products = rng.sample(products, self.num_samples)
            members.extend(dict(zip(keys, values, strict=True)) for values in products)
        members.extend(self.trials)
        return members


def load_sweep(path: str | Path) -> SweepSpec:
    """Load a sweep definition from YAML.

    The file holds the base configuration plus a ``sweep`` section::

        name: pythia-topk
        saes: [...]
        sweep:
          grid:
            saes.0.sae.k: [16, 32, 64]
            saes.0.lr: [1.0e-4, 3.0e-4]

    Parameters
    ----------
    path
        Path to the YAML file.

    Returns
    -------
    SweepSpec
        The parsed sweep.

    Raises
    ------
    ConfigError
        If the file has no ``sweep`` section.
    """
    target = Path(path)
    if not target.exists():
        raise ConfigError(f"sweep file not found: {target}")
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ConfigError(f"{target} must contain a mapping at the top level")
    base = dict(data)
    sweep = base.pop("sweep", None)
    if not isinstance(sweep, Mapping):
        raise ConfigError(f"{target} has no 'sweep' section")
    unknown = set(sweep) - {"grid", "trials", "strategy", "num_samples", "seed", "name_template"}
    if unknown:
        raise ConfigError(f"unknown sweep key(s) {sorted(unknown)}")
    return SweepSpec(
        base=base,
        grid={k: list(v) for k, v in dict(sweep.get("grid", {})).items()},
        trials=[dict(t) for t in sweep.get("trials", [])],
        strategy=str(sweep.get("strategy", "grid")),
        num_samples=int(sweep.get("num_samples", 8)),
        seed=int(sweep.get("seed", 0)),
        name_template=str(sweep.get("name_template", "{base}-{index:03d}")),
    )


def expand_sweep(spec: SweepSpec) -> list[RunConfig]:
    """Turn a sweep into a list of concrete run configurations.

    Each member gets a unique name and a ``sweep`` entry in its notes recording
    the overrides that produced it, so a result can always be traced back to
    its point in the search space.

    Parameters
    ----------
    spec
        The sweep definition.

    Returns
    -------
    list of RunConfig
        One configuration per sweep member.

    Examples
    --------
    >>> spec = SweepSpec(base={"name": "demo", "saes": [{"name": "a"}]},
    ...                  grid={"saes.0.lr": [1e-4, 3e-4]})
    >>> [c.name for c in expand_sweep(spec)]
    ['demo-000', 'demo-001']
    """
    base_name = str(spec.base.get("name", "sweep"))
    configs: list[RunConfig] = []
    for index, overrides in enumerate(spec.combinations()):
        data = copy.deepcopy(spec.base)
        for key, value in overrides.items():
            path, _ = parse_override(f"{key}=null")
            set_path(data, path, value)
        digest = hashlib.sha1(
            yaml.safe_dump(overrides, sort_keys=True).encode("utf-8")
        ).hexdigest()[:8]
        data["name"] = spec.name_template.format(base=base_name, index=index, hash=digest)
        notes = str(data.get("notes", "")).strip()
        summary = ", ".join(f"{k}={v!r}" for k, v in sorted(overrides.items()))
        data["notes"] = f"{notes}\nsweep[{index}]: {summary}".strip()
        configs.append(RunConfig.from_dict(data))
    return configs
