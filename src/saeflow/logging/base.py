"""The logger contract.

Loggers receive already-computed scalars. They never compute metrics, and a
logger that fails must not take a training run down with it -- an unreachable
W&B server is an inconvenience, not a reason to lose eight hours of GPU time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from saeflow._internal.logging_utils import get_logger

__all__ = ["BaseLogger", "Logger", "MultiLogger", "NullLogger"]

_log = get_logger(__name__)


@runtime_checkable
class Logger(Protocol):
    """Structural type for experiment loggers."""

    def log_config(self, config: Mapping[str, Any]) -> None:
        """Record the run configuration once, at start-up."""
        ...

    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        """Record a batch of scalars at ``step``."""
        ...

    def log_artifact(self, path: str | Path, *, name: str | None = None) -> None:
        """Record a file produced by the run."""
        ...

    def finish(self) -> None:
        """Flush and close."""
        ...


class BaseLogger(ABC):
    """Base class implementing the optional parts of the protocol.

    Parameters
    ----------
    prefix
        Prepended to every metric key, letting several loggers namespace the
        same stream differently.
    """

    def __init__(self, *, prefix: str = "") -> None:
        self.prefix = prefix

    def _key(self, key: str) -> str:
        return f"{self.prefix}{key}" if self.prefix else key

    def log_config(self, config: Mapping[str, Any]) -> None:  # noqa: B027 - optional hook
        """Record the run configuration. Default: no-op."""

    @abstractmethod
    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        """Record a batch of scalars at ``step``."""

    def log_artifact(  # noqa: B027 - optional hook
        self, path: str | Path, *, name: str | None = None
    ) -> None:
        """Record a file produced by the run. Default: no-op."""

    def finish(self) -> None:  # noqa: B027 - optional hook
        """Flush and close. Default: no-op."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class NullLogger(BaseLogger):
    """Discard everything. The default when no logger is configured."""

    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        """Discard the metrics."""


class MultiLogger(BaseLogger):
    """Fan out to several loggers, isolating each one's failures.

    Parameters
    ----------
    loggers
        The loggers to delegate to.
    raise_on_error
        Re-raise logging failures instead of warning. Useful in tests.

    Examples
    --------
    >>> logger = MultiLogger([NullLogger(), NullLogger()])
    >>> logger.log_metrics({"loss": 1.0}, step=0)
    """

    def __init__(self, loggers: Sequence[Logger], *, raise_on_error: bool = False) -> None:
        super().__init__()
        self.loggers = list(loggers)
        self.raise_on_error = raise_on_error
        self._failed: set[int] = set()

    def _dispatch(self, method: str, *args: Any, **kwargs: Any) -> None:
        for i, logger in enumerate(self.loggers):
            if i in self._failed:
                continue
            try:
                getattr(logger, method)(*args, **kwargs)
            except Exception as exc:
                if self.raise_on_error:
                    raise
                _log.warning(
                    "logger %s failed in %s (%s); disabling it for the rest of the run",
                    type(logger).__name__,
                    method,
                    exc,
                )
                self._failed.add(i)

    def log_config(self, config: Mapping[str, Any]) -> None:
        """Forward the configuration to every logger."""
        self._dispatch("log_config", config)

    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        """Forward the metrics to every logger."""
        self._dispatch("log_metrics", metrics, step=step)

    def log_artifact(self, path: str | Path, *, name: str | None = None) -> None:
        """Forward the artifact to every logger."""
        self._dispatch("log_artifact", path, name=name)

    def finish(self) -> None:
        """Finish every logger."""
        self._dispatch("finish")

    def __repr__(self) -> str:
        return f"MultiLogger({[type(logger).__name__ for logger in self.loggers]})"
