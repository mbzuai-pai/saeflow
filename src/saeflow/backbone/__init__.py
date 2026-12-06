"""Backbone adapters: models that produce raw activations."""

from saeflow.backbone.base import BackboneAdapter, BaseBackbone
from saeflow.backbone.builders import build_backbone
from saeflow.backbone.dit import DiTBackbone, find_block_stack
from saeflow.backbone.generic import GenericBackbone
from saeflow.backbone.language import (
    BidirectionalLMBackbone,
    CausalLMBackbone,
    TransformerLMBackbone,
    find_layer_stack,
)
from saeflow.backbone.pipeline import PipelineBackbone
from saeflow.backbone.samplers import (
    CustomTimestepSampler,
    LogitNormalTimestepSampler,
    TimestepSampler,
    UniformTimestepSampler,
    build_timestep_sampler,
)
from saeflow.backbone.stacks import block_hook_points
from saeflow.backbone.tested import TESTED_MODELS, TestedModel, tested_models
from saeflow.backbone.vision import AudioEncoderBackbone, VisionEncoderBackbone

__all__ = [
    "TESTED_MODELS",
    "AudioEncoderBackbone",
    "BackboneAdapter",
    "BaseBackbone",
    "BidirectionalLMBackbone",
    "CausalLMBackbone",
    "CustomTimestepSampler",
    "DiTBackbone",
    "GenericBackbone",
    "LogitNormalTimestepSampler",
    "PipelineBackbone",
    "TestedModel",
    "TimestepSampler",
    "TransformerLMBackbone",
    "UniformTimestepSampler",
    "VisionEncoderBackbone",
    "block_hook_points",
    "build_backbone",
    "build_timestep_sampler",
    "find_block_stack",
    "find_layer_stack",
    "tested_models",
]
