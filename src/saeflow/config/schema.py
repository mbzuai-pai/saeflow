"""Typed run configuration.

Configuration is a set of dataclasses rather than free-form dicts, so a typo
fails at parse time with the list of valid keys instead of silently taking a
default. Every config carries a ``schema_version`` and every checkpoint records
the config it was written with, which is what makes an old run reproducible
after the schema moves on.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from types import UnionType
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

from saeflow._internal.errors import ConfigError

__all__ = [
    "SCHEMA_VERSION",
    "BackboneConfig",
    "CheckpointConfig",
    "DataConfig",
    "LoggingConfig",
    "RunConfig",
    "RuntimeConfig",
    "SAEConfig",
    "TuneConfig",
    "from_mapping",
]

#: Incremented when the configuration schema changes incompatibly.
SCHEMA_VERSION = 1

T = TypeVar("T")

#: Cache of resolved dataclass annotations, keyed by class.
_HINT_CACHE: dict[type, dict[str, Any]] = {}


def from_mapping(cls: type[T], data: Mapping[str, Any]) -> T:
    """Build a dataclass from a mapping, recursively and strictly.

    Parameters
    ----------
    cls
        The target dataclass.
    data
        The mapping to convert. Unknown keys are an error.

    Returns
    -------
    object
        An instance of ``cls``.

    Raises
    ------
    ConfigError
        If ``data`` contains keys the dataclass does not declare.

    Examples
    --------
    >>> from_mapping(RuntimeConfig, {"mode": "async", "queue_depth": 4}).queue_depth
    4
    """
    if not is_dataclass(cls):
        raise ConfigError(f"{cls!r} is not a dataclass")
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(
            f"unknown key(s) {sorted(unknown)} for {cls.__name__}; valid keys are {sorted(known)}"
        )
    hints = _type_hints(cls)
    kwargs = {name: _coerce(hints.get(name), value) for name, value in data.items()}
    return cls(**kwargs)  # type: ignore[return-value]


def _type_hints(cls: type) -> dict[str, Any]:
    """Resolve a dataclass's annotations, caching the result.

    ``from __future__ import annotations`` makes every annotation a string, so
    they have to be evaluated before nested dataclasses can be recognised.
    """
    cached = _HINT_CACHE.get(cls)
    if cached is None:
        cached = get_type_hints(cls)
        _HINT_CACHE[cls] = cached
    return cached


def _coerce(annotation: Any, value: Any) -> Any:
    """Recursively convert mappings into nested dataclasses."""
    if annotation is None:
        return value
    if isinstance(annotation, type) and is_dataclass(annotation) and isinstance(value, Mapping):
        return from_mapping(annotation, value)
    origin = get_origin(annotation)
    if origin is Union or origin is UnionType:
        for candidate in get_args(annotation):
            if candidate is type(None):
                continue
            if (
                isinstance(candidate, type)
                and is_dataclass(candidate)
                and isinstance(value, Mapping)
            ):
                return from_mapping(candidate, value)
        return value
    if origin in (list, Sequence) and isinstance(value, Sequence) and not isinstance(value, str):
        args = get_args(annotation)
        inner = args[0] if args else None
        return [_coerce(inner, item) for item in value]
    return value


def _as_dict(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _as_dict(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: _as_dict(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_as_dict(v) for v in value]
    return value


#: The W&B modes ``wandb.init`` accepts.
WandbMode = Literal["online", "offline", "disabled"]


@dataclass
class BackboneConfig:
    """How to build the activation-producing model.

    Parameters
    ----------
    type
        ``"generic"``, ``"causal_lm"``, ``"bidirectional_lm"``, or ``"dit"``.
    model
        Hub id or local path for pretrained backbones. Ignored when the model
        object is supplied in Python.
    layers
        Layer indices to tap, for transformer backbones.
    blocks
        Block indices to tap, for DiT backbones.
    hook_points
        Explicit hook specifications, as an alternative to ``layers``/``blocks``.
    dtype
        Dtype to load the backbone in.
    device
        Device to place the backbone on. ``"auto"`` picks the local accelerator.
    kwargs
        Extra keyword arguments forwarded to the adapter.
    """

    type: str = "generic"
    model: str | None = None
    layers: list[int] | None = None
    blocks: list[int] | None = None
    hook_points: list[Any] = field(default_factory=list)
    dtype: str | None = None
    device: str | None = "auto"
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataConfig:
    """Where input batches come from.

    Parameters
    ----------
    type
        ``"tensor"`` for in-memory tensors, or a user-registered source name.
    batch_size
        Samples per backbone forward pass. Autotuning is allowed to change
        this: the activation buffer makes the SAE's row stream independent of
        it, and the tuner rescales ``runtime.max_steps`` so the total sample
        budget is preserved.
    shuffle
        Shuffle sample order.
    seed
        Data-order seed.
    infinite
        Loop over the dataset instead of stopping after one epoch.
    kwargs
        Source-specific arguments.
    """

    type: str = "tensor"
    batch_size: int = 8
    shuffle: bool = True
    seed: int = 0
    infinite: bool = True
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeConfig:
    """Activation transport settings.

    Parameters
    ----------
    mode
        ``"sync"`` or ``"async"``.
    queue_depth
        Producer steps buffered ahead, for the asynchronous runtime.
    max_steps
        Total producer steps for the run, counted across resumes. ``None``
        runs until the source is exhausted.
    copy_mode
        Router copy policy: ``"share"``, ``"clone"``, or ``"checked"``.
        ``None`` follows strict mode.
    strict
        Enable strict invariant checking process-wide.
    device
        Device activations are routed on. ``"auto"`` picks the local
        accelerator.
    timeout_seconds
        Backpressure timeout. ``None`` waits indefinitely.
    """

    mode: str = "sync"
    queue_depth: int = 2
    max_steps: int | None = None
    copy_mode: str | None = None
    strict: bool = False
    device: str | None = "auto"
    timeout_seconds: float | None = None


@dataclass
class SAEConfig:
    """One autoencoder and everything that trains it.

    Parameters
    ----------
    name
        Unique trainer name.
    hook
        Hook to subscribe to. ``None`` uses the backbone's only hook.
    sae
        SAE specification, for example
        ``{"class": "TopKSAE", "expansion_factor": 16, "k": 32}``.
    loss
        Loss specification. ``None`` picks the architecture's default.
    transform
        Input transform specification.
    batch_size
        Rows per optimizer step.
    buffer_capacity
        Shuffle-buffer size in rows.
    shuffle_buffer
        Shuffle rows before training.
    optimizer
        Optimizer name or spec.
    lr
        Peak learning rate.
    lr_schedule
        Learning-rate schedule spec.
    grad_clip
        Gradient-norm clip.
    dead_feature_window
        Steps of inactivity before a feature counts as dead.
    resample_dead_every
        Resample dead features every N steps.
    evaluators
        Evaluator specs run on this trainer's schedule.
    dtype
        Dtype activations are cast to before the SAE.
    """

    name: str
    hook: str | None = None
    sae: dict[str, Any] = field(
        default_factory=lambda: {"class": "TopKSAE", "expansion_factor": 8, "k": 32}
    )
    loss: Any = None
    transform: Any = None
    batch_size: int = 4096
    buffer_capacity: int | None = None
    shuffle_buffer: bool = True
    optimizer: Any = "adam"
    lr: float = 3e-4
    lr_schedule: Any = None
    grad_clip: float | None = 1.0
    dead_feature_window: int = 10_000
    resample_dead_every: int | None = None
    evaluators: list[Any] = field(default_factory=list)
    dtype: str | None = None


@dataclass
class LoggingConfig:
    """Where metrics go.

    Parameters
    ----------
    console_every
        Steps between console lines. ``0`` disables the console logger.
    jsonl
        Write a JSON Lines metric file inside the run directory.
    wandb
        Enable Weights & Biases.
    wandb_project, wandb_entity, wandb_group, wandb_tags, wandb_mode
        Standard W&B run settings.
    log_every
        Steps between metric emissions to all loggers.
    """

    console_every: int = 100
    jsonl: bool = True
    wandb: bool = False
    wandb_project: str = "saeflow"
    wandb_entity: str | None = None
    wandb_group: str | None = None
    wandb_tags: list[str] = field(default_factory=list)
    wandb_mode: WandbMode = "online"
    log_every: int = 100


@dataclass
class CheckpointConfig:
    """When and how to checkpoint.

    Parameters
    ----------
    every
        Producer steps between checkpoints. ``0`` disables periodic saves.
    keep_last
        Step directories to retain.
    keep_best
        Also retain the best checkpoint by ``monitor``.
    monitor
        Metric key deciding "best".
    mode
        ``"min"`` or ``"max"``.
    resume
        ``"auto"`` resumes the latest checkpoint if one exists, ``"never"``
        always starts fresh, or an explicit checkpoint directory.
    save_at_end
        Write a final checkpoint when training finishes.
    """

    every: int = 1000
    keep_last: int | None = 3
    keep_best: bool = True
    monitor: str = "loss"
    mode: str = "min"
    resume: str = "auto"
    save_at_end: bool = True


@dataclass
class TuneConfig:
    """Autotuning settings.

    Parameters
    ----------
    enabled
        Run the tuner before training.
    warmup_steps
        Producer steps to discard before timing, so cuDNN autotuning and
        allocator warm-up do not pollute the measurement.
    measure_steps
        Producer steps timed per candidate.
    search
        Candidate values per knob, for example
        ``{"data.batch_size": [8, 16, 32], "runtime.queue_depth": [1, 2, 4]}``.
    strategy
        ``"grid"`` or ``"coordinate"``. Coordinate descent tunes one knob at a
        time and is much cheaper on more than two knobs.
    max_trials
        Cap on candidate evaluations.
    """

    enabled: bool = False
    warmup_steps: int = 3
    measure_steps: int = 10
    search: dict[str, list[Any]] = field(default_factory=dict)
    strategy: str = "coordinate"
    max_trials: int = 24


@dataclass
class RunConfig:
    """A complete SAEFlow run.

    Parameters
    ----------
    name
        Run name; also the output subdirectory.
    seed
        Global seed.
    output_dir
        Root directory for run artifacts.
    schema_version
        Config schema version, checked on load.
    backbone, data, runtime, saes, logging, checkpoint, tune
        Section configurations.
    notes
        Free-form description recorded with the run.

    Examples
    --------
    >>> config = RunConfig(name="demo", saes=[SAEConfig(name="topk")])
    >>> config.trainer_names
    ['topk']
    """

    name: str = "saeflow-run"
    seed: int = 0
    output_dir: str = "runs"
    schema_version: int = SCHEMA_VERSION
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    data: DataConfig = field(default_factory=DataConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    saes: list[SAEConfig] = field(default_factory=list)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    tune: TuneConfig = field(default_factory=TuneConfig)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.schema_version > SCHEMA_VERSION:
            raise ConfigError(
                f"config schema_version {self.schema_version} is newer than the supported "
                f"{SCHEMA_VERSION}; upgrade saeflow"
            )
        names = [s.name for s in self.saes]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ConfigError(f"duplicate SAE trainer name(s): {duplicates}")

    @property
    def trainer_names(self) -> list[str]:
        """Names of the configured trainers."""
        return [s.name for s in self.saes]

    @property
    def run_dir(self) -> str:
        """Directory this run writes into."""
        return f"{self.output_dir.rstrip('/')}/{self.name}"

    def to_dict(self) -> dict[str, Any]:
        """Return a plain nested dict, suitable for YAML or JSON."""
        return _as_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunConfig:
        """Build a :class:`RunConfig` from a nested mapping.

        Parameters
        ----------
        data
            The mapping, typically loaded from YAML.

        Returns
        -------
        RunConfig
            The parsed configuration.
        """
        return from_mapping(cls, data)

    def replace(self, **changes: Any) -> RunConfig:
        """Return a copy with top-level fields replaced."""
        return dataclasses.replace(self, **changes)
