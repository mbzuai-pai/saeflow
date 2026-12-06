"""Weights & Biases logger."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger
from saeflow.logging.base import BaseLogger

__all__ = ["WandbLogger"]

_log = get_logger(__name__)


class WandbLogger(BaseLogger):
    """Stream metrics to Weights & Biases.

    Only rank 0 should construct one in a distributed job.

    Parameters
    ----------
    project
        W&B project name.
    name
        Run name. ``None`` lets W&B generate one.
    entity
        W&B team or user.
    group
        Run group, used to gather the members of a sweep.
    tags
        Run tags.
    config
        Initial configuration payload.
    mode
        ``"online"``, ``"offline"``, or ``"disabled"``.
    resume_id
        Existing run id to resume, so a restarted job continues one W&B run
        instead of starting a second one.
    prefix
        Prepended to every metric key.
    **init_kwargs
        Forwarded to ``wandb.init``.

    Raises
    ------
    ConfigError
        If ``wandb`` is not installed.
    """

    def __init__(
        self,
        project: str,
        *,
        name: str | None = None,
        entity: str | None = None,
        group: str | None = None,
        tags: list[str] | None = None,
        config: Mapping[str, Any] | None = None,
        mode: Literal["online", "offline", "disabled"] = "online",
        resume_id: str | None = None,
        prefix: str = "",
        **init_kwargs: Any,
    ) -> None:
        super().__init__(prefix=prefix)
        try:
            import wandb
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ConfigError(
                "WandbLogger requires the 'wandb' extra: pip install 'saeflow[wandb]'"
            ) from exc
        self._wandb = wandb
        self.run = wandb.init(
            project=project,
            name=name,
            entity=entity,
            group=group,
            tags=tags,
            config=dict(config or {}),
            mode=mode,
            id=resume_id,
            resume="allow" if resume_id else None,
            **init_kwargs,
        )

    @property
    def run_id(self) -> str | None:
        """The W&B run id, for resuming later."""
        return None if self.run is None else str(self.run.id)

    def log_config(self, config: Mapping[str, Any]) -> None:
        """Merge ``config`` into the run configuration."""
        if self.run is not None:
            self.run.config.update(dict(config), allow_val_change=True)

    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        """Send the metrics to W&B at ``step``."""
        if not metrics or self.run is None:
            return
        self.run.log({self._key(k): float(v) for k, v in metrics.items()}, step=step)

    def log_artifact(self, path: str | Path, *, name: str | None = None) -> None:
        """Upload a file as a W&B artifact."""
        if self.run is None:
            return
        target = Path(path)
        artifact = self._wandb.Artifact(name=name or target.stem, type="model")
        if target.is_dir():
            artifact.add_dir(str(target))
        else:
            artifact.add_file(str(target))
        self.run.log_artifact(artifact)

    def finish(self) -> None:
        """Close the W&B run."""
        if self.run is not None:
            self.run.finish()
            self.run = None

    def __repr__(self) -> str:
        return f"WandbLogger(run_id={self.run_id!r})"
