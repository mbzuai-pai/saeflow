# Backbones

A backbone's only job is to turn input batches into raw activations.

## Let SAEFlow pick

Most of the time you should not have to know which adapter your model needs.
`backbone_for` works it out — from the Hub config for a name, from `model.config`
and the layer stack for a module — and returns the adapter you would have
constructed yourself:

<!-- skip: downloads pythia-70m -->
```python
import saeflow as sf

backbone = sf.backbone_for("EleutherAI/pythia-70m", layers=[3, 5])
backbone.hook_names  # ('resid_post_3', 'resid_post_5')
```

It dispatches on the declared architecture, so `BertForMaskedLM` gets the
bidirectional adapter and its `encoder_layer_*` hook names, `GPTNeoXForCausalLM`
gets the causal one and `resid_post_*`, and a `ViTForImageClassification` is an
encoder stack like any other.

To see the decision — and what you would be tapping — before pulling weights:

<!-- skip: downloads a config -->
```python
report = sf.describe_model("EleutherAI/pythia-70m")
print(report.family, report.adapter, report.reason)
```

`describe_model` fetches the config, a few kilobytes, and never the weights, so it
is cheap enough to run against a 70B checkpoint you have not decided to download.

Diffusion transformers are deliberately not dispatched here: they need a timestep
sampler and a noise schedule, which are modelling choices rather than something to
infer from a name. Construct [`DiTBackbone`][saeflow.DiTBackbone] directly.

## When it cannot

An unrecognised model is not a failure — it is the generic path. If your model is
an `nn.Module`, `GenericBackbone` works as long as you say what to tap:

```python
import torch
from torch import nn

import saeflow as sf

model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32))
backbone = sf.GenericBackbone(model, [sf.HookPoint(name="hidden", module="1")])
activations = backbone.forward(torch.randn(4, 32))["hidden"]
```

It handles the three common batch shapes without configuration: a bare tensor is passed
positionally, a tuple is unpacked, and a mapping becomes keyword arguments.

## Writing an adapter

Subclass `BaseBackbone` when the call needs preparation the generic adapter cannot guess.
There are two methods, and only the first is required:

```python
class ProteinBackbone(sf.BaseBackbone):
    """ESM-style model taking pre-tokenised sequences."""

    def run_model(self, batch):
        return self.model(
            tokens=batch["tokens"].to(self.device),
            repr_layers=[self.layer],
        )

    def extract_provenance(self, batch):
        return {
            "token_ids": batch["tokens"],
            "attention_mask": batch["tokens"] != self.pad_id,
            "sample_ids": batch.get("sample_ids"),
        }
```

`BaseBackbone` handles hook installation, `no_grad`, eval mode, device placement, width
discovery, and assembling `ActivationBatch` objects. Provenance keys it understands are
`sample_ids`, `token_ids`, `attention_mask`, `timesteps`, and `spatial_shape`.

## Hook points

```python
sf.HookPoint(name="resid_post_6", module="model.layers.6")  # module output
sf.HookPoint(name="mlp_in", module="model.layers.6.mlp", site="input")  # module input
sf.HookPoint(name="attn_out", module="model.layers.6.attn", index=0)  # tuple element
sf.HookPoint(name="hidden", module="blocks.3", key="hidden_states")  # mapping key
```

`name` is the stable identity used by subscriptions and checkpoints — prefer
`"resid_post_12"` over a raw module path, so a refactor of the model does not invalidate
your configs. Bad paths fail at construction, not after the first expensive forward, and
a hook that never fires raises rather than silently yielding fewer activations.

## Diffusion transformers

A diffusion model has no single activation per input: it depends on the timestep and the
noise draw. `DiTBackbone` makes both explicit and reproducible.

<!-- skip: needs a diffusers transformer -->
```python
backbone = sf.DiTBackbone(
    transformer,
    blocks=[6, 12, 18],
    timestep_sampler={"name": "logit_normal", "mean": 0.0, "std": 1.0},
    patch_size=2,
    seed=0,
)
```

Every batch records the timestep it was captured at and the patch-grid shape, so
timestep-conditional and spatial analyses stay possible downstream. Both the timestep
sampler and the noise draw use private generators, so they never perturb the
autoencoder's RNG stream, and both are checkpointed.

If your model's signature differs from `diffusers`, override the argument names or take
full control:

<!-- skip: needs a diffusers transformer -->
```python
sf.DiTBackbone(model, blocks=[6], hidden_states_arg="x", timestep_arg="t")
sf.DiTBackbone(model, blocks=[6], call_fn=lambda m, noisy, t, batch: m(noisy, t, batch["y"]))
```

## Data sources

A source yields whatever your backbone's forward accepts. To be resumable it needs
`state_dict` / `load_state_dict`:

```python
class MySource(sf.data.BaseDataSource):
    def __iter__(self):
        while True:
            yield {"tokens": ..., "sample_ids": ...}
            self._position += self.batch_size
```

Deterministic order plus a recoverable position is what lets a resumed run continue the
same stream instead of restarting it.
