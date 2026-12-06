"""SAEFlow: streaming-first, activation-centric, distributed SAE training.

One expensive backbone forward pass produces raw activations; those activations
are fanned out to many independent sparse autoencoders that train on the fly,
on one GPU or on many, with no activation cache on disk.

The library guarantees three things, and tests them rather than asserting them:

* every activation reaches every subscribed consumer exactly once;
* the parallel layout and the throughput knobs cannot change what is computed,
  only how fast it is computed;
* a resumed run continues the stream it was interrupted in.

Examples
--------
>>> import torch
>>> from torch import nn
>>> import saeflow as sf
>>> model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 16))
>>> backbone = sf.GenericBackbone(model, [sf.HookPoint(name="hidden", module="1")])
>>> source = sf.TensorDataSource(torch.randn(512, 16), batch_size=16, infinite=True)
>>> trainers = [
...     sf.SAETrainer("topk", "hidden", sf.TopKSAE(64, 256, k=8), batch_size=128),
...     sf.SAETrainer("relu", "hidden", sf.VanillaSAE(64, 256), batch_size=128),
... ]
>>> experiment = sf.Experiment(backbone=backbone, source=source, trainers=trainers)
>>> summary = experiment.fit(max_steps=8)
>>> sorted(summary.trainer_steps)
['relu', 'topk']

Notes
-----
Names under ``saeflow.*`` are public and follow semantic versioning from 1.0.
Names under ``saeflow._internal.*`` are private and may change in any release.
"""

from saeflow._internal.errors import (
    ActivationLossError,
    BackpressureTimeout,
    CheckpointError,
    ConfigError,
    DistributedError,
    EvaluationError,
    HookError,
    SAEFlowError,
    ShapeError,
)
from saeflow._internal.flags import set_strict, strict_enabled
from saeflow._internal.logging_utils import configure_logging
from saeflow._internal.seed import seed_everything
from saeflow._version import __version__
from saeflow.activation import (
    ActivationBatch,
    ActivationConsumer,
    ActivationProducer,
    ActivationRecorder,
    ActivationRouter,
    ActivationRuntime,
    ActivationTransform,
    AsyncActivationRuntime,
    BaseActivationConsumer,
    CastDType,
    CollectingConsumer,
    Compose,
    DeliveryLedger,
    Flatten,
    HookManager,
    HookPoint,
    Identity,
    InterventionManager,
    MeanCenter,
    RunningStandardize,
    ScaleToUnitNorm,
    SelectValidTokens,
    StreamInfo,
    SyncActivationRuntime,
    build_runtime,
    build_transform,
    mean_ablate,
    zero_ablate,
)
from saeflow.activation.batch import (
    checksums_equal,
)
from saeflow.activation.hooks import extract_tensor, inject_tensor, resolve_module
from saeflow.activation.ledger import DeliveryRecord
from saeflow.activation.queue import SENTINEL, ActivationQueue, QueueStats
from saeflow.activation.router import CopyMode
from saeflow.activation.runtime import RuntimeStats, StepResult
from saeflow.activation.transform import (
    TRANSFORMS,
    DropPositions,
)
from saeflow.backbone import (
    AudioEncoderBackbone,
    BackboneAdapter,
    BaseBackbone,
    BidirectionalLMBackbone,
    CausalLMBackbone,
    CustomTimestepSampler,
    DiTBackbone,
    GenericBackbone,
    LogitNormalTimestepSampler,
    PipelineBackbone,
    TimestepSampler,
    UniformTimestepSampler,
    VisionEncoderBackbone,
    block_hook_points,
    build_backbone,
)
from saeflow.backbone.dit import find_block_stack
from saeflow.backbone.language import TransformerLMBackbone, find_layer_stack, find_layer_stacks
from saeflow.backbone.samplers import TIMESTEP_SAMPLERS, build_timestep_sampler
from saeflow.backbone.stacks import find_stack, find_stacks
from saeflow.backbone.tested import TESTED_MODELS, TestedModel, tested_models
from saeflow.backbone.zoo import FAMILIES, ModelReport, backbone_for, describe_model
from saeflow.checkpoint import CheckpointManager
from saeflow.checkpoint.manager import CHECKPOINT_FORMAT_VERSION, CheckpointPayload
from saeflow.config import (
    BackboneConfig,
    CheckpointConfig,
    DataConfig,
    LoggingConfig,
    RunConfig,
    RuntimeConfig,
    SAEConfig,
    SweepSpec,
    TuneConfig,
    expand_sweep,
    load_config,
    load_sweep,
    save_config,
)
from saeflow.config.io import apply_overrides, parse_override
from saeflow.config.schema import SCHEMA_VERSION, from_mapping
from saeflow.data import (
    DataSource,
    PromptSource,
    ShardedDataSource,
    TensorDataSource,
    TokenizedTextSource,
    build_data_source,
)
from saeflow.data.prompts import load_prompts, split_prompts
from saeflow.data.sources import IterableDataSource
from saeflow.distributed import (
    BroadcastProducer,
    DistributedContext,
    PlacementPlan,
    broadcast_batch,
    distributed_session,
    plan_placement,
)
from saeflow.distributed.placement import ParallelMode
from saeflow.evaluation import (
    EvalContext,
    EvalHoldout,
    EvaluationReport,
    EvaluationSuite,
    Evaluator,
    FeatureExample,
    FeatureExampleRecorder,
    LossRecoveredEvaluator,
    Metric,
    MetricEvaluator,
    MetricInput,
    causal_lm_cross_entropy,
    default_metrics,
    evaluator,
)
from saeflow.evaluation.evaluator import FunctionEvaluator, build_evaluator
from saeflow.evaluation.metrics import (
    METRICS,
    ActivationFrequency,
    CosineReconstruction,
    DeadFeatureFraction,
    DecoderCosineSimilarity,
    ExplainedVariance,
    FeatureOrthogonality,
    L0Sparsity,
    L1Norm,
    NormalizedReconstructionError,
    ReconstructionMSE,
    build_metric,
)
from saeflow.experiment import Experiment, RunSummary, build_trainers, probe_widths
from saeflow.logging import ConsoleLogger, JSONLinesLogger, Logger, MultiLogger, WandbLogger
from saeflow.logging.base import BaseLogger, NullLogger
from saeflow.profiling import AutoTuner, Profiler, TuneResult
from saeflow.profiling.autotune import TrialResult
from saeflow.profiling.profiler import SpanStats
from saeflow.sae import (
    SAE,
    SAE_REGISTRY,
    BatchTopKSAE,
    JumpReLUSAE,
    SAEOutput,
    TopKSAE,
    VanillaSAE,
    build_sae,
)
from saeflow.sae.jumprelu import jump_relu, step
from saeflow.scheduler import ExecutionPlan, Scheduler
from saeflow.training import (
    ActivationBuffer,
    AuxiliaryTopKLoss,
    CompositeLoss,
    FeatureStatistics,
    L0Penalty,
    Loss,
    ReconstructionLoss,
    SAETrainer,
    Schedule,
    SparsityPenalty,
    TrainerState,
    WarmupCosineSchedule,
    build_loss,
    build_schedule,
)
from saeflow.training.loss import (
    LOSSES,
    LossContext,
    LossOutput,
    default_loss_for,
)
from saeflow.training.optim import OPTIMIZERS, build_optimizer
from saeflow.training.schedule import SCHEDULES, ConstantSchedule, CosineSchedule, LinearSchedule
from saeflow.training.stats import accumulator_dtype
from saeflow.training.trainer import (
    TrainStepResult,
)

__all__ = [
    "accumulator_dtype",
    "SCHEDULES",
    "LinearSchedule",
    "CosineSchedule",
    "ConstantSchedule",
    "build_optimizer",
    "OPTIMIZERS",
    "step",
    "jump_relu",
    "SpanStats",
    "TrialResult",
    "NullLogger",
    "BaseLogger",
    "probe_widths",
    "build_evaluator",
    "FunctionEvaluator",
    "ParallelMode",
    "IterableDataSource",
    "PromptSource",
    "from_mapping",
    "SCHEMA_VERSION",
    "parse_override",
    "apply_overrides",
    "CheckpointPayload",
    "CHECKPOINT_FORMAT_VERSION",
    "find_stacks",
    "find_stack",
    "build_timestep_sampler",
    "TIMESTEP_SAMPLERS",
    "find_layer_stacks",
    "find_layer_stack",
    "TransformerLMBackbone",
    "find_block_stack",
    "StepResult",
    "RuntimeStats",
    "CopyMode",
    "SENTINEL",
    "QueueStats",
    "ActivationQueue",
    "DeliveryRecord",
    "resolve_module",
    "inject_tensor",
    "extract_tensor",
    "describe_model",
    "split_prompts",
    "tested_models",
    "backbone_for",
    "block_hook_points",
    "ModelReport",
    "FAMILIES",
    "checksums_equal",
    "TrainStepResult",
    "DropPositions",
    "TRANSFORMS",
    "default_loss_for",
    "LossOutput",
    "LossContext",
    "LOSSES",
    "build_metric",
    "ReconstructionMSE",
    "NormalizedReconstructionError",
    "L1Norm",
    "L0Sparsity",
    "FeatureOrthogonality",
    "ExplainedVariance",
    "DecoderCosineSimilarity",
    "DeadFeatureFraction",
    "CosineReconstruction",
    "ActivationFrequency",
    "METRICS",
    # version
    "__version__",
    # core protocols and containers
    "ActivationBatch",
    "ActivationConsumer",
    "BackboneAdapter",
    "Evaluator",
    "HookPoint",
    "Metric",
    "SAE",
    "SAETrainer",
    "Experiment",
    # activation layer
    "ActivationBuffer",
    "ActivationProducer",
    "ActivationRecorder",
    "ActivationRouter",
    "ActivationRuntime",
    "ActivationTransform",
    "AsyncActivationRuntime",
    "BaseActivationConsumer",
    "CastDType",
    "CollectingConsumer",
    "Compose",
    "DeliveryLedger",
    "Flatten",
    "HookManager",
    "Identity",
    "InterventionManager",
    "MeanCenter",
    "RunningStandardize",
    "ScaleToUnitNorm",
    "SelectValidTokens",
    "StreamInfo",
    "SyncActivationRuntime",
    "build_runtime",
    "build_transform",
    "mean_ablate",
    "zero_ablate",
    # backbones
    "BaseBackbone",
    "BidirectionalLMBackbone",
    "CausalLMBackbone",
    "CustomTimestepSampler",
    "DiTBackbone",
    "AudioEncoderBackbone",
    "GenericBackbone",
    "PipelineBackbone",
    "VisionEncoderBackbone",
    "LogitNormalTimestepSampler",
    "TimestepSampler",
    "UniformTimestepSampler",
    "build_backbone",
    # autoencoders
    "SAE_REGISTRY",
    "BatchTopKSAE",
    "JumpReLUSAE",
    "SAEOutput",
    "TopKSAE",
    "VanillaSAE",
    "build_sae",
    # training
    "AuxiliaryTopKLoss",
    "CompositeLoss",
    "FeatureStatistics",
    "L0Penalty",
    "Loss",
    "ReconstructionLoss",
    "Schedule",
    "SparsityPenalty",
    "TrainerState",
    "WarmupCosineSchedule",
    "build_loss",
    "build_schedule",
    # evaluation
    "EvalContext",
    "EvalHoldout",
    "EvaluationReport",
    "EvaluationSuite",
    "FeatureExample",
    "FeatureExampleRecorder",
    "LossRecoveredEvaluator",
    "MetricEvaluator",
    "MetricInput",
    "causal_lm_cross_entropy",
    "default_metrics",
    "evaluator",
    # data
    "DataSource",
    "ShardedDataSource",
    "TESTED_MODELS",
    "TensorDataSource",
    "TestedModel",
    "TokenizedTextSource",
    "build_data_source",
    # distributed and scheduling
    "BroadcastProducer",
    "DistributedContext",
    "ExecutionPlan",
    "PlacementPlan",
    "Scheduler",
    "broadcast_batch",
    "distributed_session",
    "plan_placement",
    # configuration
    "BackboneConfig",
    "CheckpointConfig",
    "DataConfig",
    "LoggingConfig",
    "RunConfig",
    "RunSummary",
    "RuntimeConfig",
    "SAEConfig",
    "SweepSpec",
    "TuneConfig",
    "build_trainers",
    "expand_sweep",
    "load_config",
    "load_prompts",
    "load_sweep",
    "save_config",
    # infrastructure
    "AutoTuner",
    "CheckpointManager",
    "ConsoleLogger",
    "JSONLinesLogger",
    "Logger",
    "MultiLogger",
    "Profiler",
    "TuneResult",
    "WandbLogger",
    # errors and globals
    "ActivationLossError",
    "BackpressureTimeout",
    "CheckpointError",
    "ConfigError",
    "EvaluationError",
    "DistributedError",
    "HookError",
    "SAEFlowError",
    "ShapeError",
    "configure_logging",
    "seed_everything",
    "set_strict",
    "strict_enabled",
]
