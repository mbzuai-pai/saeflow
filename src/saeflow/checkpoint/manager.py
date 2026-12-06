"""Checkpoint writing, rotation, and exact resume.

A resumed run must be indistinguishable from an uninterrupted one. That takes
more than model weights: optimizer moments, feature statistics, the activation
buffer's pending rows, the data source's read position, the producer's uid
counter, the delivery ledger, and every RNG stream all have to come back.

Layout on disk::

    checkpoints/
      step_000500/
        meta.json        run metadata, versions, metric summary
        shared.pt        config and run metadata -- small
        rank0.pt         this rank's autoencoders (weights, optimizer,
                         statistics), stream position, buffers, ledger, RNG
        rank1.pt
      latest -> step_000500        (a text file on platforms without symlinks)

``shared.pt`` holds what every rank agrees on: the config and the run metadata.
Trainer state lives in the rank files, written by the lowest-numbered rank that
owns each autoencoder. In ``replicated`` mode that is always rank 0, so there is
exactly one copy; in ``sharded`` mode the owners are disjoint and each rank
writes its own. Putting trainers in ``shared.pt`` would be correct only for
replicated runs -- in a sharded run rank 0 owns no trainers, and the checkpoint
would silently contain no autoencoders at all. The delivery ledger is per-rank
state for the same reason.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from saeflow._internal.errors import CheckpointError, require_supported_version
from saeflow._internal.logging_utils import get_logger
from saeflow._internal.seed import get_rng_state, set_rng_state
from saeflow.distributed.context import DistributedContext

__all__ = ["CHECKPOINT_FORMAT_VERSION", "CheckpointManager", "CheckpointPayload"]

_log = get_logger(__name__)

#: Bumped when the on-disk checkpoint layout changes incompatibly.
CHECKPOINT_FORMAT_VERSION = 1

_LATEST = "latest"


class CheckpointPayload(dict[str, Any]):
    """A loaded checkpoint.

    A plain dict with named accessors for the sections callers actually use.
    """

    @property
    def step(self) -> int:
        """Global step the checkpoint was written at."""
        return int(self.get("step", 0))

    @property
    def trainers(self) -> dict[str, Any]:
        """Per-trainer state dicts, keyed by trainer name."""
        return dict(self.get("trainers", {}))

    @property
    def producer(self) -> dict[str, Any]:
        """Producer state: uid counter and data source position."""
        return dict(self.get("producer", {}))

    @property
    def config(self) -> dict[str, Any]:
        """The run configuration recorded at save time."""
        return dict(self.get("config", {}))


class CheckpointManager:
    """Write, rotate, and restore run checkpoints.

    Parameters
    ----------
    directory
        Root directory for this run's checkpoints.
    distributed
        Distributed context. Rank 0 writes shared state; every rank writes its
        own rank file.
    keep_last
        Number of step directories to retain. ``None`` keeps everything.
    keep_best
        Also retain the best checkpoint by :attr:`monitor`.
    monitor
        Metric key used to decide "best".
    mode
        ``"min"`` or ``"max"`` for :attr:`monitor`.

    Examples
    --------
    >>> manager = CheckpointManager("runs/demo/checkpoints")  # doctest: +SKIP
    >>> manager.save(step=1000, trainers={}, config={})       # doctest: +SKIP
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        distributed: DistributedContext | None = None,
        keep_last: int | None = 3,
        keep_best: bool = True,
        monitor: str = "loss",
        mode: str = "min",
    ) -> None:
        if mode not in ("min", "max"):
            raise CheckpointError(f"mode must be 'min' or 'max', got {mode!r}")
        self.directory = Path(directory)
        self.distributed = distributed or DistributedContext.single_process()
        self.keep_last = keep_last
        self.keep_best = keep_best
        self.monitor = monitor
        self.mode = mode
        self._best_value: float | None = None
        self._warned_monitor = False
        self._best_dir: Path | None = None
        self._load_best()

    # -- paths -------------------------------------------------------------

    def step_dir(self, step: int) -> Path:
        """Return the directory a checkpoint at ``step`` lives in."""
        return self.directory / f"step_{step:09d}"

    def _rank_file(self, base: Path) -> Path:
        return base / f"rank{self.distributed.rank}.pt"

    def list_checkpoints(self) -> list[Path]:
        """Return existing checkpoint directories, oldest first."""
        if not self.directory.exists():
            return []
        return sorted(p for p in self.directory.glob("step_*") if p.is_dir())

    def latest(self) -> Path | None:
        """Return the most recent checkpoint directory, or ``None``.

        Prefers the ``latest`` pointer written at save time and falls back to
        the highest-numbered directory, so a run whose pointer was lost mid-write
        still resumes.
        """
        pointer = self.directory / _LATEST
        if pointer.is_symlink() or pointer.is_dir():
            resolved = pointer.resolve()
            if resolved.is_dir():
                return resolved
        if pointer.is_file():
            target = self.directory / pointer.read_text(encoding="utf-8").strip()
            if target.is_dir():
                return target
        existing = self.list_checkpoints()
        return existing[-1] if existing else None

    # -- writing -----------------------------------------------------------

    def save(
        self,
        *,
        step: int,
        trainers: Mapping[str, Any],
        config: Mapping[str, Any] | None = None,
        producer: Mapping[str, Any] | None = None,
        ledger: Mapping[str, Any] | None = None,
        metrics: Mapping[str, float] | None = None,
        trainer_names: Sequence[str] | None = None,
        extra: Mapping[str, Any] | None = None,
        include_rng: bool = True,
    ) -> Path:
        """Write a checkpoint for ``step``.

        Parameters
        ----------
        step
            Global step, used for the directory name and rotation order.
        trainers
            Trainer name to :meth:`~saeflow.training.trainer.SAETrainer.state_dict`.
        config
            The run configuration.
        producer
            Producer state, including the data source position.
        ledger
            Delivery ledger state.
        metrics
            Latest metrics, used for the ``best`` bookkeeping and stored in
            ``meta.json`` for later inspection.
        extra
            Anything else worth persisting.
        include_rng
            Persist RNG state. Required for bit-exact resume.

        Returns
        -------
        pathlib.Path
            The checkpoint directory.
        """
        base = self.step_dir(step)
        staging = base.with_suffix(".tmp")
        if self.distributed.is_main:
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir(parents=True, exist_ok=True)
        self.distributed.barrier()

        if self.distributed.is_main:
            torch.save(
                {
                    "format_version": CHECKPOINT_FORMAT_VERSION,
                    "step": step,
                    "config": dict(config or {}),
                    "extra": dict(extra or {}),
                },
                staging / "shared.pt",
            )
        torch.save(
            {
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "rank": self.distributed.rank,
                "world_size": self.distributed.world_size,
                "producer": dict(producer or {}),
                "trainers": dict(trainers),
                "ledger": dict(ledger or {}),
                "rng": get_rng_state() if include_rng else None,
            },
            self._rank_file(staging),
        )
        self.distributed.barrier()

        if self.distributed.is_main:
            meta = {
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "step": step,
                "world_size": self.distributed.world_size,
                "saved_at": time.time(),
                "saeflow_version": _package_version(),
                "torch_version": torch.__version__,
                "trainers": sorted(trainer_names if trainer_names is not None else trainers),
                "metrics": {k: float(v) for k, v in (metrics or {}).items()},
            }
            (staging / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            if base.exists():
                shutil.rmtree(base)
            staging.rename(base)
            self._write_latest_pointer(base)
            self._update_best(base, metrics or {})
            self._rotate()
        self.distributed.barrier()
        _log.info("wrote checkpoint %s", base)
        return base

    def _write_latest_pointer(self, target: Path) -> None:
        pointer = self.directory / _LATEST
        try:
            if pointer.is_symlink() or pointer.exists():
                pointer.unlink()
            pointer.symlink_to(target.name, target_is_directory=True)
        except OSError:
            # Windows without developer mode, or a filesystem that refuses
            # symlinks: a plain text pointer works just as well.
            pointer.write_text(target.name, encoding="utf-8")

    def _update_best(self, base: Path, metrics: Mapping[str, float]) -> None:
        if not self.keep_best:
            return
        key = self._resolve_monitor(metrics)
        if key is None:
            return
        value = float(metrics[key])
        better = (
            self._best_value is None
            or (self.mode == "min" and value < self._best_value)
            or (self.mode == "max" and value > self._best_value)
        )
        if better:
            self._best_value = value
            self._best_dir = base
            (self.directory / "best.json").write_text(
                json.dumps({"step_dir": base.name, "monitor": key, "value": value}, indent=2),
                encoding="utf-8",
            )

    def _resolve_monitor(self, metrics: Mapping[str, float]) -> str | None:
        """Return the metric key to track, or ``None`` if there isn't one.

        Metrics are namespaced by trainer -- ``"sae0/loss"``, not ``"loss"`` --
        so the obvious ``monitor="loss"`` matches nothing and ``keep_best``
        quietly does nothing while ``_rotate`` deletes the very checkpoint it was
        supposed to protect. A bare name that matches exactly one namespaced key
        resolves to it; an ambiguous one names the candidates instead of picking
        arbitrarily.
        """
        if self.monitor in metrics:
            return self.monitor
        suffix = f"/{self.monitor}"
        candidates = sorted(k for k in metrics if k.endswith(suffix))
        if len(candidates) == 1:
            return candidates[0]
        if not self._warned_monitor:
            self._warned_monitor = True
            problem = (
                f"matches {len(candidates)} metrics ({candidates})"
                if candidates
                else f"is not among the reported metrics ({sorted(metrics)[:6] or 'none yet'})"
            )
            _log.warning(
                "checkpoint monitor %r %s, so keep_best is doing nothing. Metric keys are "
                "namespaced by trainer; name one explicitly, e.g. %r",
                self.monitor,
                problem,
                candidates[0] if candidates else f"<trainer>/{self.monitor}",
            )
        return None

    def _load_best(self) -> None:
        """Restore the best-so-far marker written by an earlier run.

        Without this a resumed run treats its first checkpoint as the best one
        it has ever seen, and rotation then deletes a genuinely better earlier
        checkpoint.
        """
        record = self.directory / "best.json"
        if not (self.keep_best and record.is_file()):
            return
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
            self._best_value = float(data["value"])
            self._best_dir = self.directory / str(data["step_dir"])
        except (OSError, ValueError, KeyError, TypeError):
            _log.warning("could not read %s; starting the best-checkpoint search over", record)

    def _rotate(self) -> None:
        if self.keep_last is None:
            return
        existing = self.list_checkpoints()
        protected = set(existing[-self.keep_last :])
        if self._best_dir is not None:
            protected.add(self._best_dir)
        latest = self.latest()
        if latest is not None:
            protected.add(latest)
        for path in existing:
            if path not in protected:
                shutil.rmtree(path, ignore_errors=True)
                _log.debug("rotated out checkpoint %s", path.name)

    # -- reading -----------------------------------------------------------

    def load(
        self,
        path: str | Path | None = None,
        *,
        restore_rng: bool = True,
        map_location: str | torch.device = "cpu",
    ) -> CheckpointPayload:
        """Load a checkpoint.

        Parameters
        ----------
        path
            Checkpoint directory. ``None`` loads :meth:`latest`.
        restore_rng
            Restore the saved RNG state into this process.
        map_location
            Passed to :func:`torch.load`.

        Returns
        -------
        CheckpointPayload
            The loaded state.

        Raises
        ------
        CheckpointError
            If nothing is there, the format is too new, or the checkpoint was
            written with a different world size.
        """
        base = Path(path) if path is not None else self.latest()
        if base is None or not base.is_dir():
            raise CheckpointError(f"no checkpoint found at {path or self.directory}")

        shared_file = base / "shared.pt"
        if not shared_file.exists():
            raise CheckpointError(f"{base} is missing shared.pt; the checkpoint is incomplete")
        shared = torch.load(shared_file, map_location=map_location, weights_only=False)
        _check_version(shared.get("format_version", 0), base)

        rank_file = self._rank_file(base)
        if not rank_file.exists():
            available = sorted(p.name for p in base.glob("rank*.pt"))
            raise CheckpointError(
                f"{base} has no state for rank {self.distributed.rank} (found {available}). "
                "Resume with the world size the checkpoint was written with, or start fresh."
            )
        rank_state = torch.load(rank_file, map_location=map_location, weights_only=False)
        saved_world = int(rank_state.get("world_size", 1))
        if saved_world != self.distributed.world_size:
            raise CheckpointError(
                f"checkpoint was written with world_size={saved_world}, but this job has "
                f"{self.distributed.world_size}. The activation stream would differ; resume "
                "with the original world size."
            )

        if restore_rng and rank_state.get("rng") is not None:
            set_rng_state(rank_state["rng"])

        payload = CheckpointPayload(shared)
        payload["producer"] = rank_state.get("producer", {})
        payload["ledger"] = rank_state.get("ledger", shared.get("ledger", {}))
        payload["trainers"] = self._collect_trainers(base, rank_state, map_location, shared)
        payload["path"] = base
        _log.info("loaded checkpoint %s (step %d)", base, payload.step)
        return payload

    def _collect_trainers(
        self,
        base: Path,
        rank_state: Mapping[str, Any],
        map_location: str | torch.device,
        shared: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Merge trainer state from every rank file in the checkpoint.

        Each trainer was written by exactly one rank, which is not necessarily
        this one, so a resume has to look across the rank files rather than only
        at its own. ``shared.pt`` is consulted last for checkpoints written by
        older versions, which put trainers there.
        """
        merged: dict[str, Any] = dict(shared.get("trainers", {}))
        own = self._rank_file(base)
        for path in sorted(base.glob("rank*.pt")):
            state = (
                rank_state
                if path == own
                else torch.load(path, map_location=map_location, weights_only=False)
            )
            merged.update(state.get("trainers", {}))
        return merged

    def __repr__(self) -> str:
        return (
            f"CheckpointManager(directory={str(self.directory)!r}, "
            f"keep_last={self.keep_last}, rank={self.distributed.rank})"
        )


def _check_version(version: int, path: Path) -> None:
    require_supported_version(version, CHECKPOINT_FORMAT_VERSION, what="checkpoint", source=path)


def _package_version() -> str:
    from saeflow._version import __version__

    return __version__
