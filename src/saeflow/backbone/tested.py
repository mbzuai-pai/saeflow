"""The models SAEFlow has actually been run on.

:func:`~saeflow.backbone.zoo.backbone_for` dispatches far more architectures
than anyone has verified -- a ``model_type`` in the dispatch table means the
library knows which adapter fits, not that a forward pass was ever taken. This
is the narrower, honest claim: every row here was loaded, tapped, and driven,
and the recorded hook name and width are what came back.

``scripts/verify_zoo.py`` re-checks the table against the running library. Run it
after a ``transformers`` or ``diffusers`` upgrade; a renamed layer stack shows up
as a mismatch rather than as a bug report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["TESTED_MODELS", "TestedModel", "tested_models"]


@dataclass(frozen=True)
class TestedModel:
    """One verified model, and what tapping it yields.

    Parameters
    ----------
    model
        Hub id, exactly as passed to ``backbone_for``.
    family
        The family the dispatcher chose.
    layer
        The layer index used for the check.
    hook
        Hook name that came back.
    d_model
        Activation width observed at that hook.
    note
        What is worth knowing before tapping this one.
    call_kwargs
        For pipelines, the sampling arguments the check used. These are not
        defaults -- they are the cheapest call that produces activations.
    """

    model: str
    family: str
    layer: int
    hook: str
    d_model: int
    note: str = ""
    call_kwargs: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return the row as a plain mapping, for reporting and diffing."""
        return {
            "model": self.model,
            "family": self.family,
            "layer": self.layer,
            "hook": self.hook,
            "d_model": self.d_model,
            "note": self.note,
            "call_kwargs": dict(self.call_kwargs),
        }


#: Every model verified end to end. Grouped by family, then by width.
TESTED_MODELS: tuple[TestedModel, ...] = (
    # -- decoder-only language models -------------------------------------
    TestedModel(
        "EleutherAI/pythia-70m",
        "causal_lm",
        3,
        "resid_post_3",
        512,
        "the smoke-test backbone; two hooks and two SAEs fit on a laptop CPU",
    ),
    TestedModel(
        "HuggingFaceTB/SmolLM2-135M",
        "causal_lm",
        12,
        "resid_post_12",
        576,
        "a small modern Llama architecture",
    ),
    TestedModel(
        "openai-community/gpt2",
        "causal_lm",
        6,
        "resid_post_6",
        768,
        "learned positional embeddings rather than rotary",
    ),
    TestedModel(
        "EleutherAI/pythia-160m",
        "causal_lm",
        6,
        "resid_post_6",
        768,
        "the backbone of the 24-GPU validation campaign",
    ),
    TestedModel(
        "Qwen/Qwen2.5-0.5B",
        "causal_lm",
        12,
        "resid_post_12",
        896,
        "grouped-query attention and a tied embedding",
    ),
    TestedModel(
        "EleutherAI/pythia-410m",
        "causal_lm",
        12,
        "resid_post_12",
        1024,
        "the largest checked on CPU; comfortable on one GPU",
    ),
    # -- encoders, including the encoder half of encoder-decoders ---------
    TestedModel(
        "facebook/esm2_t6_8M_UR50D",
        "masked_lm",
        3,
        "encoder_layer_3",
        320,
        "a protein language model; positions are residues, and the vocabulary is 33",
    ),
    TestedModel(
        "google-t5/t5-small",
        "masked_lm",
        2,
        "encoder_layer_2",
        512,
        "encoder-decoder; the encoder is called directly, so no decoder inputs are "
        "needed. Pass stack='decoder' to tap the other half, with decoder_input_ids "
        "in the batch",
    ),
    TestedModel(
        "google-bert/bert-base-uncased",
        "masked_lm",
        6,
        "encoder_layer_6",
        768,
        "forwards token_type_ids",
    ),
    TestedModel(
        "FacebookAI/roberta-base",
        "masked_lm",
        6,
        "encoder_layer_6",
        768,
        "no token_type_ids; the adapter drops keys the batch lacks",
    ),
    TestedModel(
        "distilbert/distilbert-base-uncased",
        "masked_lm",
        3,
        "encoder_layer_3",
        768,
        "six layers, so a cheap encoder to iterate against",
    ),
    TestedModel(
        "microsoft/deberta-v3-small",
        "masked_lm",
        3,
        "encoder_layer_3",
        768,
        "disentangled relative attention",
    ),
    TestedModel(
        "answerdotai/ModernBERT-base",
        "masked_lm",
        10,
        "encoder_layer_10",
        768,
        "a modern encoder: rotary embeddings and no token types",
    ),
    TestedModel(
        "facebook/bart-base",
        "masked_lm",
        2,
        "encoder_layer_2",
        768,
        "encoder-decoder, same encoder-only path as T5",
    ),
    # -- vision and audio encoders ----------------------------------------
    TestedModel(
        "facebook/dinov2-small",
        "vision_encoder",
        6,
        "encoder_layer_6",
        384,
        "1370 positions: patch tokens plus a class token and register tokens",
    ),
    TestedModel(
        "google/vit-base-patch16-224",
        "vision_encoder",
        6,
        "encoder_layer_6",
        768,
        "197 positions: 196 patches plus a class token",
    ),
    TestedModel(
        "facebook/wav2vec2-base-960h",
        "audio_encoder",
        6,
        "encoder_layer_6",
        768,
        "positions are frames from the convolutional front-end, not samples",
    ),
    # -- diffusion pipelines ----------------------------------------------
    TestedModel(
        "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        "pipeline",
        0,
        "block_0",
        1152,
        "28 blocks, 4096 patch tokens at 1024x1024. Its T5 text encoder taps "
        "separately at module='text_encoder', d_model 4096 over 300 positions",
        {
            "num_inference_steps": 1,
            "guidance_scale": 0.0,
            "output_type": "latent",
            "timesteps": [400],
            "use_resolution_binning": False,
        },
    ),
    TestedModel(
        "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
        "pipeline",
        0,
        "block_0",
        1152,
        "28 blocks, 1024 patch tokens at 1024x1024. Pass "
        "intermediate_timesteps=None unless num_inference_steps is exactly 2, "
        "which the pipeline enforces itself",
        {
            "num_inference_steps": 1,
            "guidance_scale": 0.0,
            "output_type": "latent",
            "height": 1024,
            "width": 1024,
            "intermediate_timesteps": None,
        },
    ),
)


def tested_models(family: str | None = None) -> tuple[TestedModel, ...]:
    """Return the verified models, optionally filtered to one family.

    Parameters
    ----------
    family
        Family to keep, or ``None`` for all of them.

    Returns
    -------
    tuple of TestedModel
        The matching rows.
    """
    if family is None:
        return TESTED_MODELS
    return tuple(entry for entry in TESTED_MODELS if entry.family == family)
