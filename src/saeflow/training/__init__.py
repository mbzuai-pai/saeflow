"""Optimization: trainers, losses, schedules, statistics."""

from saeflow.training.buffer import ActivationBuffer
from saeflow.training.loss import (
    LOSSES,
    AuxiliaryTopKLoss,
    CompositeLoss,
    L0Penalty,
    Loss,
    LossContext,
    LossOutput,
    ReconstructionLoss,
    SparsityPenalty,
    build_loss,
    default_loss_for,
)
from saeflow.training.optim import OPTIMIZERS, build_optimizer
from saeflow.training.schedule import (
    SCHEDULES,
    ConstantSchedule,
    CosineSchedule,
    LinearSchedule,
    Schedule,
    WarmupCosineSchedule,
    build_schedule,
)
from saeflow.training.state import TrainerState
from saeflow.training.stats import FeatureStatistics
from saeflow.training.trainer import SAETrainer, TrainStepResult

__all__ = [
    "LOSSES",
    "OPTIMIZERS",
    "SCHEDULES",
    "ActivationBuffer",
    "AuxiliaryTopKLoss",
    "CompositeLoss",
    "ConstantSchedule",
    "CosineSchedule",
    "FeatureStatistics",
    "L0Penalty",
    "LinearSchedule",
    "Loss",
    "LossContext",
    "LossOutput",
    "ReconstructionLoss",
    "SAETrainer",
    "Schedule",
    "SparsityPenalty",
    "TrainStepResult",
    "TrainerState",
    "WarmupCosineSchedule",
    "build_loss",
    "build_optimizer",
    "build_schedule",
    "default_loss_for",
]
