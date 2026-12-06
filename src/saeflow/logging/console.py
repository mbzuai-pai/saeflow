"""Console and JSONL loggers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from saeflow._internal.logging_utils import get_logger
from saeflow.logging.base import BaseLogger

__all__ = ["ConsoleLogger", "JSONLinesLogger"]

_log = get_logger(__name__)


class ConsoleLogger(BaseLogger):
    """Print a compact metric line every ``every`` steps.

    Parameters
    ----------
    every
        Steps between printed lines.
    keys
        Metric keys to show. ``None`` shows a short automatic selection --
        loss, L0, and dead-feature fraction -- because printing 200 metrics per
        line is unreadable.
    max_keys
        Cap on automatically selected keys.
    prefix
        Prepended to every metric key.
    """

    #: Substrings that mark a metric as interesting enough for the console.
    INTERESTING = ("loss", "/l0", "dead_fraction", "explained_variance", "rows_per_second")

    def __init__(
        self,
        *,
        every: int = 100,
        keys: list[str] | None = None,
        max_keys: int = 6,
        prefix: str = "",
    ) -> None:
        super().__init__(prefix=prefix)
        self.every = max(1, every)
        self.keys = keys
        self.max_keys = max_keys

    def log_config(self, config: Mapping[str, Any]) -> None:
        """Print the configuration as indented JSON."""
        _log.info("run config:\n%s", json.dumps(_jsonable(config), indent=2, sort_keys=True))

    def _select(self, metrics: Mapping[str, float]) -> list[str]:
        if self.keys is not None:
            return [k for k in self.keys if k in metrics]
        chosen = [k for k in metrics if any(token in k for token in self.INTERESTING)]
        return sorted(chosen)[: self.max_keys]

    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        """Print the selected metrics when ``step`` is on the interval."""
        if step % self.every or not metrics:
            return
        parts = " ".join(f"{self._key(k)}={metrics[k]:.4g}" for k in self._select(metrics))
        _log.info("step %-8d %s", step, parts)

    def log_artifact(self, path: str | Path, *, name: str | None = None) -> None:
        """Note the artifact path."""
        _log.info("artifact %s -> %s", name or Path(path).name, path)


class JSONLinesLogger(BaseLogger):
    """Append every metric dict to a JSON Lines file.

    The simplest durable record of a run: greppable, appendable, and readable
    with ``pandas.read_json(..., lines=True)`` afterwards.

    Parameters
    ----------
    path
        Destination file. Parent directories are created.
    prefix
        Prepended to every metric key.
    flush_every
        Flush to disk every N writes. A crashed run keeps everything up to the
        last flush.
    """

    def __init__(self, path: str | Path, *, prefix: str = "", flush_every: int = 20) -> None:
        super().__init__(prefix=prefix)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")
        self.flush_every = max(1, flush_every)
        self._writes = 0

    def log_config(self, config: Mapping[str, Any]) -> None:
        """Write a ``{"event": "config"}`` record."""
        self._write({"event": "config", "config": _jsonable(config)})

    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        """Write a ``{"event": "metrics"}`` record."""
        if not metrics:
            return
        self._write(
            {
                "event": "metrics",
                "step": step,
                **{self._key(k): float(v) for k, v in metrics.items()},
            }
        )

    def log_artifact(self, path: str | Path, *, name: str | None = None) -> None:
        """Write a ``{"event": "artifact"}`` record."""
        self._write({"event": "artifact", "name": name or Path(path).name, "path": str(path)})

    def _write(self, record: dict[str, Any]) -> None:
        self._handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._writes += 1
        if self._writes % self.flush_every == 0:
            self._handle.flush()

    def finish(self) -> None:
        """Flush and close the file."""
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()

    def __repr__(self) -> str:
        return f"JSONLinesLogger(path={str(self.path)!r})"


def _jsonable(value: Any) -> Any:
    """Coerce a value into something ``json.dumps`` accepts."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return repr(value)
