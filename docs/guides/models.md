# Models

Two different claims live on this page, and it is worth keeping them apart.

`backbone_for` **dispatches** roughly sixty `model_type` values. That means the
library knows which adapter fits the architecture — it does not mean anyone has
taken a forward pass. Ask it and see:

<!-- skip: downloads a config -->
```python
import saeflow as sf

print(sf.describe_model("Qwen/Qwen2.5-0.5B"))
# ModelReport(family='causal_lm', adapter=CausalLMBackbone, stacks=none found)
```

That reads the config, a few kilobytes, and never the weights — cheap enough to
run before deciding whether to pull a checkpoint.

The tables below are the narrower claim: every one of these was loaded, tapped,
and driven, and the width and hook name recorded are what came back.
`scripts/verify_zoo.py` re-checks them against the running library, so a
`transformers` release that renames a layer stack shows up as a mismatch rather
than as a bug report.

## Verified models

### Decoder-only language models

`CausalLMBackbone` — taps the residual stream after each block.

| Model | `d_model` | Example hook | Notes |
| --- | --- | --- | --- |
| `EleutherAI/pythia-70m` | 512 | `resid_post_3` | the smoke-test backbone; two hooks and two SAEs fit on a laptop CPU |
| `HuggingFaceTB/SmolLM2-135M` | 576 | `resid_post_12` | a small modern Llama architecture |
| `openai-community/gpt2` | 768 | `resid_post_6` | learned positional embeddings rather than rotary |
| `EleutherAI/pythia-160m` | 768 | `resid_post_6` | the backbone of the 24-GPU validation campaign |
| `Qwen/Qwen2.5-0.5B` | 896 | `resid_post_12` | grouped-query attention and a tied embedding |
| `EleutherAI/pythia-410m` | 1024 | `resid_post_12` | the largest checked on CPU; comfortable on one GPU |

### Encoders

`BidirectionalLMBackbone` — taps each encoder layer's output. Encoder-decoders tap their encoder, and the decoder is not run.

| Model | `d_model` | Example hook | Notes |
| --- | --- | --- | --- |
| `facebook/esm2_t6_8M_UR50D` | 320 | `encoder_layer_3` | a protein language model; positions are residues, and the vocabulary is 33 |
| `google-t5/t5-small` | 512 | `encoder_layer_2` | encoder-decoder; the encoder is called directly, so no decoder inputs are needed. Pass stack='decoder' to tap the other half, with decoder_input_ids in the batch |
| `google-bert/bert-base-uncased` | 768 | `encoder_layer_6` | forwards token_type_ids |
| `FacebookAI/roberta-base` | 768 | `encoder_layer_6` | no token_type_ids; the adapter drops keys the batch lacks |
| `distilbert/distilbert-base-uncased` | 768 | `encoder_layer_3` | six layers, so a cheap encoder to iterate against |
| `microsoft/deberta-v3-small` | 768 | `encoder_layer_3` | disentangled relative attention |
| `answerdotai/ModernBERT-base` | 768 | `encoder_layer_10` | a modern encoder: rotary embeddings and no token types |
| `facebook/bart-base` | 768 | `encoder_layer_2` | encoder-decoder, same encoder-only path as T5 |

### Vision encoders

`VisionEncoderBackbone` — same shape, but the batch key is `pixel_values`.

| Model | `d_model` | Example hook | Notes |
| --- | --- | --- | --- |
| `facebook/dinov2-small` | 384 | `encoder_layer_6` | 1370 positions: patch tokens plus a class token and register tokens |
| `google/vit-base-patch16-224` | 768 | `encoder_layer_6` | 197 positions: 196 patches plus a class token |

### Audio encoders

`AudioEncoderBackbone` — the batch key is `input_values`.

| Model | `d_model` | Example hook | Notes |
| --- | --- | --- | --- |
| `facebook/wav2vec2-base-960h` | 768 | `encoder_layer_6` | positions are frames from the convolutional front-end, not samples |

### Diffusion pipelines

`PipelineBackbone` — the pipeline runs a sampling loop and the hooks fire once per step. See [below](#diffusion-pipelines-in-detail).

| Model | `d_model` | Example hook | Notes |
| --- | --- | --- | --- |
| `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS` | 1152 | `block_0` | 28 blocks, 4096 patch tokens at 1024x1024. Its T5 text encoder taps separately at module='text_encoder', d_model 4096 over 300 positions |
| `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers` | 1152 | `block_0` | 28 blocks, 1024 patch tokens at 1024x1024. Pass intermediate_timesteps=None unless num_inference_steps is exactly 2, which the pipeline enforces itself |
## Using them

One line, if the dispatcher recognises the model:

<!-- skip: downloads a model -->
```python
import saeflow as sf

backbone = sf.backbone_for("EleutherAI/pythia-160m", layers=[3, 6], dtype="bfloat16")
backbone.hook_names
# ('resid_post_3', 'resid_post_6')
```

`layers` accepts negative indices, counting from the end, so `layers=[-1]` is the
last block without your having to know the depth.

Encoders differ only in the batch they take. A vision tower wants pixels:

<!-- skip: downloads a model -->
```python
import torch

backbone = sf.backbone_for("facebook/dinov2-small", layers=[6])
captured = backbone({"pixel_values": torch.randn(4, 3, 518, 518)})
captured["encoder_layer_6"].values.shape
# torch.Size([4, 1370, 384])   patches, plus a class token and register tokens
```

An encoder-decoder taps its encoder, and the decoder never runs — which is both
the correct activation and the cheaper pass:

<!-- skip: downloads a model -->
```python
backbone = sf.backbone_for("google-t5/t5-small", layers=[2])
backbone.hook_names
# ('encoder_layer_2',)
```

Pass `stack="decoder"` to tap the other half instead; that batch needs
`decoder_input_ids`.

### When it refuses

A dual-tower model has no single right answer, so nothing is guessed:

<!-- skip: raises by design -->
```python
sf.describe_model("openai/clip-vit-base-patch32")
# ConfigError: CLIP has a text tower and a vision tower, so there is no single
# right answer to which one to tap. Load it yourself and construct the adapter
# you want -- VisionEncoderBackbone(model.vision_model, ...) or
# BidirectionalLMBackbone(model.text_model, ...).
```

## Diffusion pipelines in detail

A diffusion pipeline is not called once. It runs a sampling loop, and the
transformer fires once per denoising step, so the interesting activations come
from inside a procedure rather than from a forward pass.

`PipelineBackbone` separates the two roles: the pipeline is what gets called, and
`module` names the `nn.Module` inside it that carries the taps.

<!-- skip: needs diffusers and an accelerator -->
```python
import torch
import saeflow as sf
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(
    "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", dtype=torch.bfloat16
)

backbone = sf.backbone_for(
    pipe,
    layers=[0, -1],
    device="cuda",
    reduce="concat",  # keep every denoising step
    call_kwargs={
        "num_inference_steps": 1,
        "guidance_scale": 0.0,
        "output_type": "latent",  # skip the VAE; nothing needs the image
        "timesteps": [400],
        "use_resolution_binning": False,
    },
)

captured = backbone({"prompt": ["a photo of a cat", "a red bicycle"]})
captured["block_0"].values.shape
# torch.Size([2, 4096, 1152])   two prompts, 4096 patch tokens, width 1152
```

Feed it prompts with [`PromptSource`](../api/backbone.md#saeflow.data.prompts),
which reads a JSONL, JSON, or text file and does no tokenising — the pipeline
handles that itself:

<!-- skip: needs a prompt file -->
```python
source = sf.PromptSource("prompts.jsonl", batch_size=8)
```

### Declare what happens when a hook fires more than once

With `num_inference_steps=2` the transformer runs twice, and each tapped block
produces two activations. `reduce` decides what happens to them:

| `reduce` | Result at 2 steps | Use when |
| --- | --- | --- |
| `"concat"` | `(4, 4096, 1152)` — both steps, as more rows | You want the trajectory. Usually this. |
| `"last"` | `(2, 4096, 1152)` — the final step only | You want the end of the trajectory specifically. |
| omitted | `HookError` | — |

Omitting it is an error on purpose. The previous behaviour was to keep the last
firing and discard the rest in silence, which at four steps quietly threw away
three quarters of activations the backbone had just paid to compute.

### The block update, not the residual stream

`site="delta"` captures a block's output minus its input — the update that block
contributes rather than the stream it sits on. Measured on SANA-Sprint, block 0
at 1024x1024:

| Site | Norm |
| --- | --- |
| `"output"` (the stream) | 2900.9 |
| `"delta"` (the update) | 2627.4 |

The subtraction is done in float32 even when the model runs in bfloat16: the
difference of two nearby activations is mostly cancellation, and the update is
exactly the small quantity being cancelled.

### Tapping the text encoder instead

The text encoder is another module in the same pipeline, so it taps the same way
— point `module` at it and name hooks relative to it:

<!-- skip: needs the pipeline above -->
```python
backbone = sf.PipelineBackbone(
    pipe,
    module="text_encoder",  # PixArt's is a T5EncoderModel
    hook_points=[sf.HookPoint(name="text_12", module="encoder.block.12", index=0, reduce="concat")],
    call=lambda pipeline, batch: pipeline(
        prompt=batch["prompt"],
        num_inference_steps=1,
        output_type="latent",
        timesteps=[400],
        use_resolution_binning=False,
    ),
)
backbone({"prompt": ["a photo of a cat"]})["text_12"].values.shape
# torch.Size([1, 300, 4096])
```

`index=0` is there because a T5 block returns a tuple; `call` is the escape hatch
for a pipeline whose arguments `call_kwargs` cannot express.

### Pipelines that need particular arguments

The sampling arguments stay yours, deliberately — the library does not know
whether you want one step or fifty, and guessing wrongly changes what the SAE
learns. Two that bit during verification:

- **SANA-Sprint** enforces `intermediate_timesteps=None` unless
  `num_inference_steps` is exactly 2, and raises otherwise.
- **PixArt** needs `use_resolution_binning=False` for a fixed resolution, and
  takes an explicit `timesteps=[...]` list.

Both are recorded in `sf.TESTED_MODELS`, whose rows carry the exact call that
produced the numbers above:

```python
import saeflow as sf

(entry,) = [e for e in sf.TESTED_MODELS if "Sana" in e.model]
entry.call_kwargs
```

## Anything else

If the dispatcher does not recognise a model, nothing is lost — name the taps
yourself:

<!-- skip: model is the reader's -->
```python
backbone = sf.GenericBackbone(model, hook_points=["mid=encoder.layers.4"])
```

`sf.describe_model(model).stacks` lists the candidate layer stacks it found,
which is usually enough to write that line.
