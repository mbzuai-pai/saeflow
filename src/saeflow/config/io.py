"""Loading and saving run configurations."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from saeflow._internal.errors import ConfigError
from saeflow.config.schema import RunConfig

__all__ = ["apply_overrides", "load_config", "parse_override", "save_config"]


def load_config(path: str | Path, *, overrides: Sequence[str] = ()) -> RunConfig:
    """Load a YAML or JSON run configuration.

    Parameters
    ----------
    path
        Path to a ``.yaml``, ``.yml``, or ``.json`` file.
    overrides
        ``dotted.key=value`` strings applied after loading, in order. Values
        are parsed as YAML, so ``lr=1e-4``, ``saes.0.batch_size=8192``, and
        ``runtime.max_steps=null`` all work.

    Returns
    -------
    RunConfig
        The parsed configuration.

    Raises
    ------
    ConfigError
        If the file is missing or does not contain a mapping.
    """
    target = Path(path)
    if not target.exists():
        raise ConfigError(f"config file not found: {target}")
    text = target.read_text(encoding="utf-8")
    data = json.loads(text) if target.suffix == ".json" else yaml.safe_load(text)
    if not isinstance(data, Mapping):
        raise ConfigError(
            f"{target} must contain a mapping at the top level, got {type(data).__name__}"
        )
    merged = apply_overrides(dict(data), overrides)
    return RunConfig.from_dict(merged)


def save_config(config: RunConfig | Mapping[str, Any], path: str | Path) -> Path:
    """Write a configuration to YAML or JSON.

    Parameters
    ----------
    config
        The configuration to write.
    path
        Destination. ``.json`` produces JSON; anything else produces YAML.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = config.to_dict() if isinstance(config, RunConfig) else dict(config)
    if target.suffix == ".json":
        target.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    else:
        target.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return target


def parse_override(text: str) -> tuple[list[str | int], Any]:
    """Split a ``dotted.key=value`` override into a path and a parsed value.

    Parameters
    ----------
    text
        The override string.

    Returns
    -------
    tuple
        ``(path, value)`` where ``path`` is a list of keys and list indices.

    Examples
    --------
    >>> parse_override("saes.0.lr=1e-4")
    (['saes', 0, 'lr'], 0.0001)
    >>> parse_override("runtime.mode=async")
    (['runtime', 'mode'], 'async')
    """
    if "=" not in text:
        raise ConfigError(f"override {text!r} must be of the form dotted.key=value")
    key, raw = text.split("=", 1)
    path: list[str | int] = [int(p) if p.isdigit() else p for p in key.strip().split(".")]
    if not path or path == [""]:
        raise ConfigError(f"override {text!r} has an empty key")
    return path, _parse_scalar(raw)


def _parse_scalar(raw: str) -> Any:
    """Parse an override value, tolerating YAML 1.1's exponent quirk.

    ``yaml.safe_load`` follows YAML 1.1, which requires a decimal point in
    exponent notation: ``1.0e-4`` parses as a float but ``1e-4`` comes back as
    the string ``"1e-4"``. Learning rates are written the second way far more
    often than the first, and a silently-stringified learning rate is a
    miserable thing to debug, so fall back to Python's own numeric parsing.
    """
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            pass
        try:
            return float(text)
        except ValueError:
            return value
    return value


def apply_overrides(data: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply ``dotted.key=value`` overrides to a nested mapping, in place.

    Parameters
    ----------
    data
        The mapping to modify.
    overrides
        Override strings.

    Returns
    -------
    dict
        ``data``, for chaining.

    Examples
    --------
    >>> apply_overrides({"a": {"b": 1}}, ["a.b=2"])
    {'a': {'b': 2}}
    """
    for override in overrides:
        path, value = parse_override(override)
        set_path(data, path, value)
    return data


def set_path(data: Any, path: Sequence[str | int], value: Any) -> None:
    """Set a nested key, creating intermediate dicts as needed.

    Parameters
    ----------
    data
        A dict or list to modify.
    path
        Sequence of keys and list indices.
    value
        The value to set.

    Raises
    ------
    ConfigError
        If the path does not fit the structure of ``data``.
    """
    cursor: Any = data
    for i, key in enumerate(path[:-1]):
        nxt = path[i + 1]
        if isinstance(key, int):
            if not isinstance(cursor, list) or key >= len(cursor):
                raise ConfigError(f"cannot index [{key}] while applying override path {list(path)}")
            cursor = cursor[key]
        else:
            if not isinstance(cursor, dict):
                raise ConfigError(f"cannot descend into {key!r} while applying {list(path)}")
            if key not in cursor or cursor[key] is None:
                cursor[key] = [] if isinstance(nxt, int) else {}
            cursor = cursor[key]
    last = path[-1]
    if isinstance(last, int):
        if not isinstance(cursor, list) or last >= len(cursor):
            raise ConfigError(
                f"cannot set index [{last}] while applying override path {list(path)}"
            )
        cursor[last] = value
    elif isinstance(cursor, dict):
        cursor[last] = value
    else:
        raise ConfigError(f"cannot set {last!r} on a {type(cursor).__name__}")
