"""Adapters for transformer encoders that read pixels or waveforms.

These are the same shape as a text encoder -- a stack of blocks over a sequence
of tokens -- and so reuse :class:`~saeflow.backbone.language.TransformerLMBackbone`
wholesale. Only the input differs: a patch embedding takes ``pixel_values`` and
an audio front-end takes ``input_values``, where a text encoder takes
``input_ids``. Dispatching a vision tower to the text adapter fails at the first
forward, which is why these exist as separate families rather than as a keyword.
"""

from __future__ import annotations

from typing import ClassVar

from saeflow.backbone.language import TransformerLMBackbone

__all__ = ["AudioEncoderBackbone", "VisionEncoderBackbone"]


class VisionEncoderBackbone(TransformerLMBackbone):
    """Adapter for vision transformers: ViT, DINOv2, DeiT, BEiT, SigLIP towers.

    Hooks each encoder layer's output, so the hook names are
    ``encoder_layer_<layer>``. The captured sequence is patch tokens, plus
    whatever class or register tokens the model prepends -- DINOv2 has both, and
    they are ordinary rows to an autoencoder.

    Parameters
    ----------
    model, hook_points, layers, stack, hook_prefix, device, dtype, freeze, forward_keys
        See :class:`~saeflow.backbone.language.TransformerLMBackbone`; this
        subclass only changes the defaults described above.

    Examples
    --------
    >>> backbone = VisionEncoderBackbone.from_pretrained(  # doctest: +SKIP
    ...     "facebook/dinov2-base", layers=[6]
    ... )
    >>> backbone.hook_names  # doctest: +SKIP
    ('encoder_layer_6',)
    """

    default_hook_prefix = "encoder_layer"
    default_forward_keys = ("pixel_values",)
    hf_auto_class: ClassVar[str] = "AutoModel"


class AudioEncoderBackbone(TransformerLMBackbone):
    """Adapter for audio transformers: Wav2Vec2, HuBERT, WavLM.

    Hooks each encoder layer's output. The captured sequence is frames of the
    convolutional front-end's output, not raw samples.

    Parameters
    ----------
    model, hook_points, layers, stack, hook_prefix, device, dtype, freeze, forward_keys
        See :class:`~saeflow.backbone.language.TransformerLMBackbone`; this
        subclass only changes the defaults described above.
    """

    default_hook_prefix = "encoder_layer"
    default_forward_keys = ("input_values", "attention_mask")
    hf_auto_class: ClassVar[str] = "AutoModel"
