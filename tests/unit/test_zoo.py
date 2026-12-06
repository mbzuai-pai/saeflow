"""Choosing a backbone adapter from the model itself."""

from __future__ import annotations

import pytest
import torch
from tests._helpers.models import ToyCausalLM, ToyDiT
from torch import nn

import saeflow as sf
from saeflow._internal.errors import ConfigError


def _with_config(model: nn.Module, **fields: object) -> nn.Module:
    """Attach a stand-in for a Hugging Face config."""
    model.config = type("Config", (), fields)()  # type: ignore[assignment]
    return model


@pytest.mark.parametrize(
    ("architecture", "family"),
    [
        ("GPTNeoXForCausalLM", "causal_lm"),
        ("LlamaForCausalLM", "causal_lm"),
        ("GPT2LMHeadModel", "causal_lm"),
        # ForConditionalGeneration alone does not mean encoder-decoder: a
        # multimodal decoder declares it too, and is dispatched as causal.
        ("LlavaForConditionalGeneration", "causal_lm"),
        ("BertForMaskedLM", "masked_lm"),
        ("RobertaForSequenceClassification", "masked_lm"),
        ("ViTForImageClassification", "vision_encoder"),
        ("Wav2Vec2ForCTC", "audio_encoder"),
    ],
)
def test_the_architecture_name_decides_the_family(architecture, family):
    model = _with_config(ToyCausalLM(num_layers=2), architectures=[architecture])
    assert sf.describe_model(model).family == family


def test_an_encoder_decoder_is_decided_before_its_architecture_name():
    """T5 and BART declare ForConditionalGeneration and are not causal.

    Dispatching them as causal sent them to ``AutoModelForCausalLM``, which
    refuses to load either -- so the flag is checked before the suffix.
    """
    model = _with_config(
        ToyCausalLM(num_layers=2),
        architectures=["T5ForConditionalGeneration"],
        is_encoder_decoder=True,
    )
    report = sf.describe_model(model)
    assert report.family == "masked_lm"
    assert "encoder_decoder" in report.reason


@pytest.mark.parametrize("model_type", ["vit", "dinov2", "beit", "swin"])
def test_a_vision_encoder_gets_the_adapter_that_forwards_pixels(model_type):
    model = _with_config(ToyCausalLM(num_layers=2), model_type=model_type)
    assert sf.describe_model(model).family == "vision_encoder"
    assert sf.VisionEncoderBackbone.default_forward_keys == ("pixel_values",)


@pytest.mark.parametrize("model_type", ["wav2vec2", "hubert", "wavlm"])
def test_an_audio_encoder_gets_the_adapter_that_forwards_waveforms(model_type):
    model = _with_config(ToyCausalLM(num_layers=2), model_type=model_type)
    assert sf.describe_model(model).family == "audio_encoder"
    assert "input_values" in sf.AudioEncoderBackbone.default_forward_keys


@pytest.mark.parametrize("model_type", ["clip", "siglip", "whisper"])
def test_a_dual_tower_model_is_refused_with_the_options(model_type):
    """Guessing which tower to tap is wrong half the time, so it does not guess."""
    model = _with_config(ToyCausalLM(num_layers=2), model_type=model_type)
    with pytest.raises(ConfigError, match="no single right answer"):
        sf.describe_model(model)


def test_model_type_settles_what_the_architecture_name_cannot():
    # A bare `BertModel` ends in neither ForMaskedLM nor ForCausalLM.
    model = _with_config(ToyCausalLM(num_layers=2), architectures=["BertModel"], model_type="bert")
    report = sf.describe_model(model)
    assert report.family == "masked_lm"
    assert "bert" in report.reason


def test_a_plain_module_is_generic_and_says_so():
    report = sf.describe_model(nn.Sequential(nn.Linear(4, 4)))
    assert report.family == "generic"
    assert report.adapter == "GenericBackbone"


def test_the_report_names_every_candidate_stack():
    model = _with_config(ToyCausalLM(num_layers=5), architectures=["LlamaForCausalLM"])
    assert sf.describe_model(model).stacks == {"model.layers": 5}


def test_dispatch_builds_a_working_causal_backbone():
    model = _with_config(
        ToyCausalLM(vocab_size=32, d_model=16, num_layers=3), architectures=["LlamaForCausalLM"]
    )
    backbone = sf.backbone_for(model, layers=[0, 2], device="cpu")
    assert isinstance(backbone, sf.CausalLMBackbone)
    assert backbone.hook_names == ("resid_post_0", "resid_post_2")

    tokens = torch.randint(0, 32, (2, 6))
    captured = backbone.forward({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)})
    assert captured["resid_post_0"].values.shape == (2, 6, 16)


def test_dispatch_builds_a_bidirectional_backbone_with_its_own_hook_names():
    model = _with_config(
        ToyCausalLM(vocab_size=32, d_model=16, num_layers=3), architectures=["BertForMaskedLM"]
    )
    backbone = sf.backbone_for(model, layers=[1], device="cpu")
    assert isinstance(backbone, sf.BidirectionalLMBackbone)
    assert backbone.hook_names == ("encoder_layer_1",)


def test_an_unrecognised_module_without_hook_points_is_a_clear_error():
    with pytest.raises(sf.ConfigError, match="no default tap"):
        sf.backbone_for(nn.Sequential(nn.Linear(4, 4)))


def test_an_unrecognised_module_with_hook_points_falls_back_to_generic():
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU())
    backbone = sf.backbone_for(
        model, hook_points=[sf.HookPoint(name="h", module="0")], device="cpu"
    )
    assert isinstance(backbone, sf.GenericBackbone)
    assert backbone.forward(torch.randn(3, 4))["h"].values.shape == (3, 8)


def test_a_diffusion_transformer_is_not_dispatched_here():
    # DiTBackbone needs a timestep sampler and a noise schedule. Those are
    # modelling choices, not something to infer from an architecture name.
    report = sf.describe_model(ToyDiT())
    assert report.family == "generic"
