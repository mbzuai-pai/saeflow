"""High-level orchestration.

:class:`Experiment` wires the pieces together and owns the outer loop: build
the backbone and the trainers, plan the parallel layout, resume if a checkpoint
exists, drive the runtime, log, checkpoint, and shut down cleanly. Everything
it does is available piecemeal -- the class exists so that the common case is
five lines, not so that the parts are inaccessible.

Examples
--------
>>> import torch
>>> from torch import nn
>>> import saeflow as sf
>>> model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))
>>> backbone = sf.GenericBackbone(model, [sf.HookPoint(name="hidden", module="1")])
>>> source = sf.TensorDataSource(torch.randn(256, 16), batch_size=8, infinite=True)
>>> trainer = sf.SAETrainer("topk", "hidden", sf.TopKSAE(32, 128, k=8), batch_size=64)
>>> experiment = sf.Experiment(backbone=backbone, source=source, trainers=[trainer])
>>> summary = experiment.fit(max_steps=4)
>>> summary.steps
4
"""

from __future__ import annotations

import contextlib
import signal
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

import torch

from saeflow._internal.errors import ConfigError
from saeflow._internal.flags import set_strict
from saeflow._internal.logging_utils import configure_logging, get_logger
from saeflow._internal.seed import seed_everything
from saeflow.activation.consumer import ActivationConsumer
from saeflow.activation.router import ActivationRouter
from saeflow.activation.runtime import ActivationProducer, ActivationRuntime, build_runtime
from saeflow.backbone.base import BackboneAdapter
from saeflow.backbone.builders import build_backbone
from saeflow.checkpoint.manager import CheckpointManager
from saeflow.config.io import save_config
from saeflow.config.schema import RunConfig, SAEConfig
from saeflow.data.builders import build_data_source
from saeflow.data.sources import DataSource, ShardedDataSource
from saeflow.distributed.context import DistributedContext
from saeflow.distributed.placement import ParallelMode, PlacementPlan, plan_placement
from saeflow.distributed.transport import BroadcastProducer
from saeflow.evaluation.evaluator import EvaluationReport, Evaluator
from saeflow.logging.base import Logger, MultiLogger, NullLogger
from saeflow.logging.console import ConsoleLogger, JSONLinesLogger
from saeflow.profiling.autotune import AutoTuner, TuneResult
from saeflow.profiling.profiler import Profiler
from saeflow.sae.base import build_sae
from saeflow.scheduler.scheduler import ExecutionPlan, Scheduler
from saeflow.training.trainer import SAETrainer

__all__ = ["Experiment", "RunSummary", "build_trainers", "probe_widths"]

_log = get_logger(__name__)


@dataclass
class RunSummary:
    """What a completed :meth:`Experiment.fit` produced.

    Parameters
    ----------
    steps
        Producer steps executed in this call.
    rows
        Activation vectors produced.
    seconds
        Wall-clock duration.
    trainer_steps
        Optimizer steps per trainer.
    metrics
        Final metrics from every trainer plus runtime counters.
    reports
        Final evaluation reports, keyed by trainer name.
    checkpoint
        Path of the last checkpoint written, if any.
    interrupted
        Whether the run stopped early because a shutdown signal arrived.
    """

    steps: int = 0
    rows: int = 0
    seconds: float = 0.0
    trainer_steps: dict[str, int] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    reports: dict[str, list[EvaluationReport]] = field(default_factory=dict)
    checkpoint: Path | None = None
    interrupted: bool = False

    @property
    def rows_per_second(self) -> float:
        """Activation vectors produced per second."""
        return self.rows / self.seconds if self.seconds > 0 else 0.0

    def summary(self) -> str:
        """Return a short human-readable report."""
        lines = [
            f"run finished: {self.steps} step(s), {self.rows:,} activation rows, "
            f"{self.seconds:.1f}s ({self.rows_per_second:,.0f} rows/s)"
            + (" [interrupted]" if self.interrupted else "")
        ]
        for name, step in sorted(self.trainer_steps.items()):
            lines.append(f"  {name}: {step} optimizer step(s)")
        failures = [
            (name, report)
            for name, reports in self.reports.items()
            for report in reports
            if not report.ok
        ]
        for name, report in failures:
            lines.append(f"  evaluator {name}/{report.name} failed: {report.error}")
        return "\n".join(lines)


def probe_widths(backbone: BackboneAdapter, source: DataSource) -> dict[str, int]:
    """Discover each hook's activation width without disturbing the stream.

    Parameters
    ----------
    backbone
        The adapter to probe.
    source
        The data source; its read position is saved and restored, so probing
        does not consume training data.

    Returns
    -------
    dict of str to int
        Activation width per hook name.
    """
    known = backbone.d_models() if hasattr(backbone, "d_models") else {}
    if known and set(known) >= set(backbone.hook_names):
        return dict(known)
    state = source.state_dict()
    try:
        batch = next(iter(source))
        captured = backbone.forward(batch)
        return {name: value.d_model for name, value in captured.items()}
    finally:
        source.load_state_dict(state)


def build_trainers(
    specs: Sequence[SAEConfig],
    *,
    widths: Mapping[str, int],
    hook_names: Sequence[str],
    device: torch.device | str | None = None,
    distributed: DistributedContext | None = None,
    seed: int = 0,
    extra_evaluators: Mapping[str, Sequence[Evaluator]] | None = None,
) -> list[SAETrainer]:
    """Instantiate trainers from configuration.

    Parameters
    ----------
    specs
        The ``saes`` section of a run configuration.
    widths
        Activation width per hook, from :func:`probe_widths`.
    hook_names
        Hooks the backbone produces, used to default ``spec.hook``.
    device
        Device to place the autoencoders on.
    distributed
        Context used for gradient averaging.
    seed
        Base seed; trainer ``i`` uses ``seed + i`` for its shuffle buffer so
        that sibling autoencoders do not see identical row orders.
    extra_evaluators
        Additional evaluators per trainer name, supplied from Python.

    Returns
    -------
    list of SAETrainer
        One trainer per spec.

    Raises
    ------
    ConfigError
        If a spec names an unknown hook, or omits one when several exist.
    """
    unknown = sorted(set(extra_evaluators or {}) - {spec.name for spec in specs})
    if unknown:
        # Keys are trainer names. A typo used to be discarded in silence, so the
        # run trained perfectly and simply never ran the evaluator you attached.
        raise ConfigError(
            f"extra_evaluators names no such trainer: {unknown}. "
            f"Trainers in this config are {sorted(spec.name for spec in specs)}."
        )
    trainers: list[SAETrainer] = []
    for index, spec in enumerate(specs):
        hook = spec.hook
        if hook is None:
            if len(hook_names) != 1:
                raise ConfigError(
                    f"SAE {spec.name!r} must name a hook; the backbone produces {list(hook_names)}"
                )
            hook = hook_names[0]
        if hook not in widths:
            raise ConfigError(
                f"SAE {spec.name!r} subscribes to unknown hook {hook!r}; "
                f"available: {sorted(widths)}"
            )
        sae = build_sae(spec.sae, d_model=widths[hook], device=device, dtype=spec.dtype)
        evaluators = list(spec.evaluators) + list((extra_evaluators or {}).get(spec.name, []))
        trainers.append(
            SAETrainer(
                spec.name,
                hook,
                sae,
                loss=spec.loss,
                transform=spec.transform,
                batch_size=spec.batch_size,
                buffer_capacity=spec.buffer_capacity,
                shuffle_buffer=spec.shuffle_buffer,
                buffer_seed=seed + index,
                optimizer=spec.optimizer,
                lr=spec.lr,
                lr_schedule=spec.lr_schedule,
                grad_clip=spec.grad_clip,
                dead_feature_window=spec.dead_feature_window,
                resample_dead_every=spec.resample_dead_every,
                evaluators=evaluators,
                device=device,
                dtype=spec.dtype,
                distributed=distributed,
            )
        )
    return trainers


class Experiment:
    """Run one backbone against many sparse autoencoders.

    Parameters
    ----------
    backbone
        The activation producer.
    source
        The data source feeding it.
    trainers
        The autoencoder trainers. Names must be unique.
    consumers
        Additional non-training consumers on the same stream -- a recorder, a
        feature cataloguer, a probe. They receive every batch their hooks
        subscribe to, exist on every rank, and are not checkpointed.
    config
        The run configuration, when there is one. Used for logging, checkpoint
        provenance, and autotuning.
    distributed
        Distributed context. ``None`` runs single-process.
    placement
        Parallel layout. ``None`` plans one from ``parallel_mode``.
    parallel_mode
        ``"replicated"``, ``"sharded"``, or ``"auto"``.
    scheduler
        Execution knobs. ``None`` builds one from ``config``.
    logger
        Metric sink. ``None`` builds one from ``config``.
    checkpoint
        Checkpoint manager. ``None`` builds one from ``config``.
    profiler
        Profiler. ``None`` builds an enabled one.
    run_dir
        Output directory. ``None`` derives it from ``config``.
    seed
        Global seed, applied at construction.
    log_every
        Producer steps between metric emissions.
    """

    def __init__(
        self,
        *,
        backbone: BackboneAdapter | None,
        source: DataSource | None,
        trainers: Sequence[SAETrainer],
        consumers: Sequence[ActivationConsumer] = (),
        config: RunConfig | None = None,
        distributed: DistributedContext | None = None,
        placement: PlacementPlan | None = None,
        parallel_mode: ParallelMode = "auto",
        scheduler: Scheduler | None = None,
        logger: Logger | None = None,
        checkpoint: CheckpointManager | None = None,
        profiler: Profiler | None = None,
        run_dir: str | Path | None = None,
        seed: int | None = None,
        log_every: int | None = None,
    ) -> None:
        self.config = config
        self.distributed = distributed or DistributedContext.single_process()
        self.seed = seed if seed is not None else (config.seed if config else 0)
        seed_everything(self.seed + self.distributed.rank)

        if config is not None and config.runtime.strict:
            set_strict(True)

        self.backbone = backbone
        self.source = source
        all_trainers = list(trainers)
        self.consumers = list(consumers)
        names = [t.name for t in all_trainers] + [c.name for c in self.consumers]
        if len(set(names)) != len(names):
            raise ConfigError(f"duplicate consumer name(s) in {names}")

        self.placement = placement or plan_placement(
            [t.name for t in all_trainers], context=self.distributed, mode=parallel_mode
        )
        local = set(self.placement.trainers_for(self.distributed.rank))
        self.trainers = [t for t in all_trainers if t.name in local]
        self.all_trainer_names = [t.name for t in all_trainers]
        # Every hook in the run, not this rank's share. BroadcastProducer sends
        # one tensor per hook name, so the tuple has to be identical and equally
        # ordered on every rank -- a rank that lists only the hooks its own
        # autoencoders subscribe to expects the wrong number of tensors and the
        # whole job hangs in the collective, before it can log a single step.
        self._all_hook_names = tuple(
            dict.fromkeys(name for c in (*all_trainers, *self.consumers) for name in c.hook_names)
        )

        self._run_dir_given = run_dir is not None
        self.run_dir = (
            Path(run_dir) if run_dir else Path(config.run_dir if config else "runs/saeflow")
        )
        self.log_every = (
            log_every if log_every is not None else (config.logging.log_every if config else 100)
        )

        self.scheduler = scheduler or self._default_scheduler()
        self.logger = logger if logger is not None else self._default_logger()
        self.checkpoints = checkpoint if checkpoint is not None else self._default_checkpoints()
        self.profiler = profiler or Profiler(device=self._device())

        self._widths: dict[str, int] = {}
        self._global_step = 0
        self._stop_requested = False
        self._previous_handlers: dict[int, Any] = {}
        self._resumed_from: Path | None = None

        if self.backbone is not None:
            for trainer in self.trainers:
                trainer.attach_backbone(self.backbone)

    # -- construction helpers ---------------------------------------------

    def _device(self) -> torch.device:
        """Return the device this run places work on.

        ``runtime.device`` defaults to the string ``"auto"``, which
        :meth:`DistributedContext.device` expects to receive as ``None``.
        Resolving it in one place keeps the profiler, the scheduler, the
        producer, and the autotune benchmark on the same device -- they used to
        disagree, so pinning ``runtime.device`` tuned one GPU and ran on another.
        """
        preferred = self.config.runtime.device if self.config else None
        return self.distributed.device(None if preferred == "auto" else preferred)

    def _default_scheduler(self) -> Scheduler:
        if self.config is None:
            return Scheduler(device=self._device())
        return Scheduler(
            ExecutionPlan(
                data_batch_size=self.config.data.batch_size,
                queue_depth=self.config.runtime.queue_depth,
                runtime_mode=self.config.runtime.mode,
                copy_mode=self.config.runtime.copy_mode,
            ),
            device=self._device(),
        )

    def _default_logger(self) -> Logger:
        """Pick a logger when the caller did not supply one.

        Without a config there used to be no logger at all, so a run built
        directly from Python printed nothing, wrote no ``metrics.jsonl``, and
        left no checkpoints -- even when ``run_dir`` was passed -- while the
        guides told the reader to open exactly that file. A training loop that
        reports nothing looks broken, so the console sink is on by default and
        naming a ``run_dir`` also gets the file.
        """
        if not self.distributed.is_main:
            return NullLogger()
        if self.config is None:
            sinks: list[Logger] = [ConsoleLogger(every=self.log_every)]
            if self._run_dir_given:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                sinks.append(JSONLinesLogger(self.run_dir / "metrics.jsonl"))
            return MultiLogger(sinks)
        sinks = []
        if self.config.logging.console_every:
            sinks.append(ConsoleLogger(every=self.config.logging.console_every))
        if self.config.logging.jsonl:
            sinks.append(JSONLinesLogger(self.run_dir / "metrics.jsonl"))
        if self.config.logging.wandb:
            from saeflow.logging.wandb import WandbLogger

            sinks.append(
                WandbLogger(
                    project=self.config.logging.wandb_project,
                    name=self.config.name,
                    entity=self.config.logging.wandb_entity,
                    group=self.config.logging.wandb_group,
                    tags=list(self.config.logging.wandb_tags),
                    config=self.config.to_dict(),
                    mode=self.config.logging.wandb_mode,
                )
            )
        return MultiLogger(sinks) if sinks else NullLogger()

    def _default_checkpoints(self) -> CheckpointManager | None:
        if self.config is None:
            # Naming a run directory is a request for output in it. Without one
            # there is nowhere obvious to write, so nothing is written.
            if not self._run_dir_given:
                return None
            return CheckpointManager(self.run_dir / "checkpoints", distributed=self.distributed)
        return CheckpointManager(
            self.run_dir / "checkpoints",
            distributed=self.distributed,
            keep_last=self.config.checkpoint.keep_last,
            keep_best=self.config.checkpoint.keep_best,
            monitor=self.config.checkpoint.monitor,
            mode=self.config.checkpoint.mode,
        )

    @classmethod
    def from_config(
        cls,
        config: RunConfig,
        *,
        model: Any | None = None,
        data: Any | None = None,
        distributed: DistributedContext | None = None,
        parallel_mode: ParallelMode = "auto",
        extra_evaluators: Mapping[str, Sequence[Evaluator]] | None = None,
        **kwargs: Any,
    ) -> Experiment:
        """Build a fully wired experiment from a configuration.

        Parameters
        ----------
        config
            The run configuration.
        model
            A backbone adapter or ``nn.Module``, for backbones that cannot be
            named in the config (``generic`` and ``dit``).
        data
            A data source or tensor payload, overriding ``config.data``.
        distributed
            Distributed context. ``None`` reads the environment.
        parallel_mode
            Parallel layout to plan.
        extra_evaluators
            Additional evaluators per trainer name.
        **kwargs
            Forwarded to :class:`Experiment`.

        Returns
        -------
        Experiment
            The constructed experiment.
        """
        ctx = distributed or DistributedContext.from_env()
        configure_logging(rank=ctx.rank)
        if config.runtime.strict:
            set_strict(True)
        # Seed before anything is constructed: autoencoder initialisation draws
        # from the global RNG, so seeding only in __init__ would make the
        # initial weights depend on whatever the process did beforehand.
        seed_everything(config.seed + ctx.rank)

        device = ctx.device(config.runtime.device if config.runtime.device != "auto" else None)
        placement = plan_placement(config.trainer_names, context=ctx, mode=parallel_mode)

        backbone: BackboneAdapter | None = None
        source: DataSource | None = None
        widths: dict[str, int] = {}
        hook_names: tuple[str, ...] = ()

        if placement.produces(ctx.rank):
            backbone = build_backbone(config.backbone, model=model)
            source = build_data_source(config.data, data=data)
            if placement.mode == "replicated" and ctx.world_size > 1:
                source = ShardedDataSource(source, rank=ctx.rank, world_size=ctx.world_size)
            widths = probe_widths(backbone, source)
            hook_names = tuple(backbone.hook_names)

        if ctx.is_distributed:
            # Non-producing ranks still need the hook layout to build trainers.
            payload = ctx.gather_object({"widths": widths, "hooks": list(hook_names)})
            for item in payload:
                if item["hooks"]:
                    widths = dict(item["widths"])
                    hook_names = tuple(item["hooks"])
                    break

        trainers = build_trainers(
            config.saes,
            widths=widths,
            hook_names=hook_names,
            device=device,
            distributed=ctx if placement.needs_gradient_sync else None,
            seed=config.seed,
            extra_evaluators=extra_evaluators,
        )
        experiment = cls(
            backbone=backbone,
            source=source,
            trainers=trainers,
            config=config,
            distributed=ctx,
            placement=placement,
            **kwargs,
        )
        experiment._widths = dict(widths)
        return experiment

    # -- runtime construction ---------------------------------------------

    def widths(self) -> dict[str, int]:
        """Return the activation width per hook, probing if necessary."""
        if not self._widths and self.backbone is not None and self.source is not None:
            self._widths = probe_widths(self.backbone, self.source)
        return dict(self._widths)

    @property
    def hook_names(self) -> tuple[str, ...]:
        """Hooks this run captures.

        A sharded rank hosting no backbone still has to build a router, so the
        names come from every autoencoder in the run -- not the subset this rank
        owns. The activation broadcast sends one tensor per name, so the ranks
        must agree on the list exactly.
        """
        if self.backbone is not None:
            return tuple(self.backbone.hook_names)
        return self._all_hook_names or tuple(self._widths)

    def build_producer(self, *, max_steps: int | None = None) -> Any:
        """Construct the producer for this rank.

        Parameters
        ----------
        max_steps
            Producer steps to run.

        Returns
        -------
        object
            An :class:`~saeflow.activation.runtime.ActivationProducer`, or a
            :class:`~saeflow.distributed.transport.BroadcastProducer` wrapping
            it in sharded mode.
        """
        device = self._device()
        local: ActivationProducer | None = None
        if self.backbone is not None and self.source is not None:
            local = ActivationProducer(
                self.backbone, self.source, device=device, max_steps=max_steps
            )
        if not self.placement.needs_broadcast:
            if local is None:
                raise ConfigError(
                    f"rank {self.distributed.rank} has no backbone but the placement does not "
                    "broadcast activations; check the parallel mode"
                )
            return local
        return BroadcastProducer(
            local,
            hook_names=self.hook_names,
            context=self.distributed,
            src=self.placement.producer_ranks[0],
            device=device,
            max_steps=max_steps,
        )

    def build_runtime(self, *, max_steps: int | None = None) -> ActivationRuntime:
        """Construct the activation runtime for this rank.

        Parameters
        ----------
        max_steps
            Producer steps to run.

        Returns
        -------
        ActivationRuntime
            A runtime wired to this rank's trainers.
        """
        plan = self.scheduler.plan
        router = ActivationRouter(
            [*self.trainers, *self.consumers],
            hook_names=self.hook_names,
            copy_mode=plan.copy_mode,  # type: ignore[arg-type]
        )
        return build_runtime(
            self.build_producer(max_steps=max_steps),
            router,
            mode=plan.runtime_mode,
            rank=self.distributed.rank,
            world_size=self.distributed.world_size,
            queue_depth=plan.queue_depth,
            timeout=self.config.runtime.timeout_seconds if self.config else None,
            d_model=self.widths(),
        )

    # -- signals -----------------------------------------------------------

    def _install_signal_handlers(self) -> None:
        def _handler(signum: int, _frame: FrameType | None) -> None:
            if self._stop_requested:  # pragma: no cover - second signal
                raise KeyboardInterrupt
            self._stop_requested = True
            _log.warning(
                "received signal %d; finishing the current step and checkpointing before exit",
                signum,
            )

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self._previous_handlers[sig] = signal.signal(sig, _handler)
            except ValueError:  # pragma: no cover - not on the main thread
                _log.debug("cannot install handler for signal %d off the main thread", sig)

    def _restore_signal_handlers(self) -> None:
        for sig, handler in self._previous_handlers.items():
            with contextlib.suppress(ValueError):  # pragma: no cover - off the main thread
                signal.signal(sig, handler)
        self._previous_handlers.clear()

    # -- checkpointing -----------------------------------------------------

    def save_checkpoint(self, *, step: int, producer: Any, ledger: Any) -> Path | None:
        """Write a checkpoint of the current state.

        Parameters
        ----------
        step
            Global producer step.
        producer
            The producer, for its stream position.
        ledger
            The router's delivery ledger.

        Returns
        -------
        pathlib.Path or None
            The checkpoint directory, or ``None`` if checkpointing is off.
        """
        if self.checkpoints is None:
            return None
        return self.checkpoints.save(
            step=step,
            trainers={
                t.name: t.state_dict()
                for t in self.trainers
                if self.placement.writer_for(t.name) == self.distributed.rank
            },
            trainer_names=sorted(self.placement.assignments),
            config=self.config.to_dict() if self.config else {},
            producer=producer.state_dict() if hasattr(producer, "state_dict") else {},
            ledger=ledger.state_dict() if hasattr(ledger, "state_dict") else {},
            metrics=self.metrics(),
        )

    def maybe_resume(self, producer: Any, ledger: Any) -> Path | None:
        """Restore the latest checkpoint when the config asks for it.

        Parameters
        ----------
        producer
            The producer to restore the stream position into.
        ledger
            The delivery ledger to restore.

        Returns
        -------
        pathlib.Path or None
            The checkpoint that was loaded, or ``None``.
        """
        if self.checkpoints is None:
            return None
        policy = self.config.checkpoint.resume if self.config else "auto"
        if policy == "never":
            return None
        target = None if policy == "auto" else Path(policy)
        if target is None and self.checkpoints.latest() is None:
            return None
        payload = self.checkpoints.load(target)
        saved = payload.trainers
        for trainer in self.trainers:
            if trainer.name in saved:
                trainer.load_state_dict(saved[trainer.name])
            else:
                _log.warning(
                    "checkpoint has no state for trainer %r; starting it fresh", trainer.name
                )
        if payload.producer and hasattr(producer, "load_state_dict"):
            producer.load_state_dict(payload.producer)
        if payload.get("ledger") and hasattr(ledger, "load_state_dict"):
            ledger.load_state_dict(payload["ledger"])
        self._global_step = payload.step
        self._resumed_from = payload.get("path")
        _log.info("resumed from %s at step %d", self._resumed_from, self._global_step)
        return self._resumed_from

    # -- metrics -----------------------------------------------------------

    def metrics(self) -> dict[str, float]:
        """Return the latest metrics from every local trainer."""
        out: dict[str, float] = {}
        for trainer in self.trainers:
            out.update(trainer.metrics())
        for consumer in self.consumers:
            summary: Callable[[], Mapping[str, float]] | None = getattr(consumer, "summary", None)
            if callable(summary):
                out.update({f"{consumer.name}/{k}": v for k, v in summary().items()})
        return out

    # -- autotune ----------------------------------------------------------

    def autotune(self, *, search: Mapping[str, Sequence[Any]] | None = None) -> TuneResult | None:
        """Search execution knobs for maximum activation throughput.

        Runs before training on throwaway components, so it cannot perturb the
        model state, and only searches knobs that provably do not change what
        is computed.

        Parameters
        ----------
        search
            Candidate values per knob. ``None`` uses ``config.tune.search``.

        Returns
        -------
        TuneResult or None
            The result, or ``None`` when autotuning is disabled or this rank
            does not produce activations.
        """
        if self.config is None:
            if search is None:
                return None
            tune_cfg = None
        else:
            tune_cfg = self.config.tune
            if search is None:
                if not tune_cfg.enabled or not tune_cfg.search:
                    return None
                search = tune_cfg.search
        if self.backbone is None or self.source is None:
            return None
        assert search is not None

        # data.batch_size is inert only while every transform is stateless; a
        # running normalisation applies whatever estimate it had when a row
        # arrived, so regrouping the rows moves the early scaling. Drop the knob
        # rather than tune a run into slightly different results.
        allowed = AutoTuner.safe_keys_for(t.transform for t in self.trainers)
        dropped = sorted(set(search) - allowed)
        if dropped:
            _log.warning(
                "not autotuning %s: a stateful transform (%s) makes it change training "
                "results, and the tuner only searches knobs that cannot",
                dropped,
                ", ".join(
                    type(t.transform).__name__ for t in self.trainers if t.transform.is_stateful
                ),
            )
            search = {k: v for k, v in search.items() if k in allowed}
            if not search:
                return None

        warmup = tune_cfg.warmup_steps if tune_cfg else 3
        measure_steps = tune_cfg.measure_steps if tune_cfg else 10
        tuner = AutoTuner(
            search,
            strategy=tune_cfg.strategy if tune_cfg else "coordinate",
            max_trials=tune_cfg.max_trials if tune_cfg else 24,
        )
        original_plan = self.scheduler.plan
        original_batch = self.config.data.batch_size if self.config else None
        original_max_steps = self.config.runtime.max_steps if self.config else None

        def _measure(values: Mapping[str, Any]) -> float:
            return self._benchmark(values, warmup=warmup, steps=measure_steps)

        try:
            result = tuner.tune(_measure, baseline=original_plan.as_dict())
        finally:
            self.scheduler.plan = original_plan
            if original_batch is not None and self.config is not None:
                self.config.data.batch_size = original_batch
        self.scheduler.update(result.best)
        if self.config is not None and "data.batch_size" in result.best:
            tuned_batch = int(result.best["data.batch_size"])
            self.config.data.batch_size = tuned_batch
            self._rescale_step_budget(original_batch, tuned_batch, original_max_steps)
        _log.info("%s", result.summary())
        self.logger.log_metrics(result.as_metrics(), step=self._global_step)
        return result

    def _rescale_step_budget(
        self, old_batch: int | None, new_batch: int, max_steps: int | None
    ) -> None:
        """Keep the run's sample budget constant when the batch size changes.

        ``runtime.max_steps`` counts *producer* steps, so doubling the producer
        batch size would otherwise double the data a step-budgeted run trains
        on -- an execution knob quietly changing the training schedule. Rescale
        the budget so the same samples are consumed either way.
        """
        if self.config is None or not old_batch or not max_steps or new_batch == old_batch:
            return
        total_samples = max_steps * old_batch
        rescaled = max(1, -(-total_samples // new_batch))
        self.config.runtime.max_steps = rescaled
        _log.info(
            "autotune changed data.batch_size %d -> %d; runtime.max_steps rescaled %d -> %d "
            "to keep the sample budget at %d",
            old_batch,
            new_batch,
            max_steps,
            rescaled,
            total_samples,
        )

    def _benchmark(self, values: Mapping[str, Any], *, warmup: int, steps: int) -> float:
        """Time one candidate on throwaway trainers and a rewound data source."""
        assert self.backbone is not None and self.source is not None
        self.scheduler.update(values)
        if "data.batch_size" in values and self.config is not None:
            self.config.data.batch_size = int(values["data.batch_size"])
            self.source = build_data_source(self.config.data)

        probes = self._clone_trainers()
        state = self.source.state_dict()
        # The candidate's copy_mode, not a hardcoded one: copy_mode is in
        # AutoTuner.SAFE_KEYS and actively searched, so pinning it here made
        # every candidate measure identically and the tuner pick among them on
        # noise -- including "checked", which costs several times "share".
        router = ActivationRouter(
            probes,
            hook_names=self.hook_names,
            copy_mode=self.scheduler.plan.copy_mode,  # type: ignore[arg-type]
        )
        producer = ActivationProducer(
            self.backbone,
            self.source,
            device=self._device(),
            max_steps=warmup + steps,
        )
        runtime = build_runtime(
            producer,
            router,
            mode=self.scheduler.plan.runtime_mode,
            queue_depth=self.scheduler.plan.queue_depth,
            d_model=self.widths(),
        )
        rows = 0
        start = 0.0
        try:
            for i, result in enumerate(runtime.stream()):
                if i == warmup:
                    start = time.perf_counter()
                    rows = 0
                if i >= warmup:
                    rows += result.rows
        finally:
            self.source.load_state_dict(state)
        elapsed = time.perf_counter() - start if start else 0.0
        return rows / elapsed if elapsed > 0 else 0.0

    def _clone_trainers(self) -> list[SAETrainer]:
        """Build fresh trainers matching the live ones, for benchmarking.

        The transform and the loss are copied too. Without them the probe
        measures a different workload than the run it is tuning: a row-dropping
        transform changes how quickly the buffer fills and therefore how many
        optimizer steps happen per producer step, and the objective sets the
        cost of the backward pass. Deep copies, so a probe cannot write into the
        live trainer's running statistics.
        """
        probes: list[SAETrainer] = []
        for trainer in self.trainers:
            sae = type(trainer.sae).from_config(
                trainer.sae.get_config(), device=str(trainer.device)
            )
            probes.append(
                SAETrainer(
                    trainer.name,
                    trainer.hook_name,
                    sae,
                    batch_size=trainer.batch_size,
                    buffer_capacity=trainer.buffer.capacity,
                    shuffle_buffer=trainer.buffer.shuffle,
                    device=str(trainer.device),
                    holdout=False,
                    grad_clip=trainer.grad_clip,
                    transform=deepcopy(trainer.transform),
                    loss=deepcopy(trainer.loss),
                )
            )
        return probes

    # -- training ----------------------------------------------------------

    def fit(self, max_steps: int | None = None) -> RunSummary:
        """Train until the step budget or the data source is exhausted.

        Parameters
        ----------
        max_steps
            Total producer steps for the run, *including* steps already
            completed before a resume: a run interrupted at step 12 of
            ``max_steps=24`` executes the remaining 12. ``None`` uses
            ``config.runtime.max_steps``, and ``None`` there runs until the
            data source is exhausted.

        Returns
        -------
        RunSummary
            Counters, final metrics, and the last checkpoint path. ``steps``
            counts the steps executed by *this* call, not the run total.
        """
        budget = (
            max_steps
            if max_steps is not None
            else (self.config.runtime.max_steps if self.config else None)
        )
        if self.config is not None and self.distributed.is_main:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            save_config(self.config, self.run_dir / "config.yaml")
            self.logger.log_config(self.config.to_dict())
        _log.info("%s", self.placement.describe())

        # ``max_steps`` bounds the producer's lifetime step count, and a resumed
        # producer restores that count, so a run interrupted at step 12 of 24
        # executes the remaining 12 without any budget arithmetic here.
        runtime = self.build_runtime(max_steps=budget)
        self.maybe_resume(runtime.producer, runtime.router.ledger)

        checkpoint_every = self.config.checkpoint.every if self.config else 0
        summary = RunSummary()
        start = time.perf_counter()
        self.profiler.reset()
        self._stop_requested = False
        self._install_signal_handlers()

        try:
            for result in runtime.stream():
                self._global_step += 1
                summary.steps += 1
                summary.rows += result.rows
                self.profiler.record("backbone", result.produce_seconds)
                self.profiler.record("sae", result.route_seconds)
                self.profiler.count("rows", result.rows)

                if self._global_step % self.log_every == 0:
                    self._emit_metrics(runtime)
                if checkpoint_every and self._global_step % checkpoint_every == 0:
                    summary.checkpoint = self.save_checkpoint(
                        step=self._global_step,
                        producer=runtime.producer,
                        ledger=runtime.router.ledger,
                    )
                if self._stop_any():
                    summary.interrupted = True
                    break
        finally:
            self._restore_signal_handlers()

        # The runtime can route more steps than it yielded: an early break leaves
        # batches in the async queue, and those are flushed through the router
        # rather than discarded. runtime.stats is the authoritative count, and
        # the delivery ledger is checked against it.
        self._global_step += max(0, runtime.stats.steps - summary.steps)
        summary.steps = runtime.stats.steps
        summary.rows = runtime.stats.rows
        summary.seconds = time.perf_counter() - start
        summary.trainer_steps = {t.name: t.step for t in self.trainers}
        summary.reports = {t.name: list(t.last_reports) for t in self.trainers}
        summary.metrics = self._emit_metrics(runtime, final=True)
        if self.config is None or self.config.checkpoint.save_at_end or summary.interrupted:
            summary.checkpoint = (
                self.save_checkpoint(
                    step=self._global_step,
                    producer=runtime.producer,
                    ledger=runtime.router.ledger,
                )
                or summary.checkpoint
            )
        _log.info("%s", summary.summary())
        return summary

    def _stop_any(self) -> bool:
        """Whether *any* rank has been asked to stop.

        Slurm delivers a preemption signal to one process, not to the group, so
        a per-rank flag makes the ranks disagree about whether the loop is over.
        The rank that saw the signal walks into the checkpoint barrier while the
        others walk into the next gradient all-reduce, and the job wedges until
        both time out -- losing the checkpoint the signal handler exists to
        write. One cheap reduction per step buys agreement.
        """
        if not self.distributed.is_distributed:
            return self._stop_requested
        local = 1.0 if self._stop_requested else 0.0
        # The control group, not the default one: in sharded placement the
        # activation broadcast runs on the producer thread, and a reduction
        # sharing that group can interleave with it differently on different
        # ranks and wedge the job.
        reduced = self.distributed.all_reduce_scalars(
            {"stop": local}, op="max", group=self.distributed.control_group()
        )
        self._stop_requested = reduced["stop"] > 0.0
        return self._stop_requested

    def _emit_metrics(self, runtime: ActivationRuntime, *, final: bool = False) -> dict[str, float]:
        metrics = self.metrics()
        metrics.update(runtime.stats.as_dict())
        metrics.update(runtime.router.ledger.summary())
        metrics.update(self.profiler.report())
        if final:
            metrics["run/final"] = 1.0
        self.logger.log_metrics(metrics, step=self._global_step)
        return metrics

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Flush loggers and tear the process group down.

        The second half of that used to be only a promise in this docstring, so
        every distributed run exited with torch's warning that
        ``destroy_process_group()`` was never called. :meth:`shutdown` is
        idempotent and does nothing in a single process, so calling it here is
        safe whether or not this run created the group.
        """
        self.logger.finish()
        self.distributed.shutdown()

    def __enter__(self) -> Experiment:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"Experiment(trainers={[t.name for t in self.trainers]}, "
            f"mode={self.placement.mode}, rank={self.distributed.rank}/"
            f"{self.distributed.world_size}, step={self._global_step})"
        )
