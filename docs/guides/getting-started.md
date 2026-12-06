# Getting started

## Install

SAEFlow is not on PyPI yet, so install from source:

```bash
git clone https://github.com/mbzuai-pai/saeflow
cd saeflow
pip install -e ".[transformers]"   # language-model backbones and text data
```

Extras: `transformers` for language models and text data, `diffusers` for
diffusion transformers, `wandb` for W&B logging, `all` for everything. The core
package needs none of them — `nn.Module` backbones and tensor data sources work
out of the box.

Once 0.x is published the usual `pip install saeflow` will work; until then the
above is the only path, and this page will change when that stops being true.

Python ≥ 3.11 and PyTorch ≥ 2.4. CUDA and ROCm both work.

## Your first run

Any `nn.Module` can be a backbone. Tap it by module path:

```python
import torch
from torch import nn
import saeflow as sf

model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 64))
backbone = sf.GenericBackbone(model, [sf.HookPoint(name="hidden", module="1")])
source = sf.TensorDataSource(torch.randn(8192, 64), batch_size=32, infinite=True)

trainer = sf.SAETrainer(
    "topk",
    "hidden",
    sf.TopKSAE(256, 2048, k=32),
    batch_size=1024,
    lr=3e-4,
    evaluators=[{"name": "metrics", "every": 10}],
)

with sf.Experiment(backbone=backbone, source=source, trainers=[trainer]) as run:
    summary = run.fit(max_steps=2000)

print(summary.summary())
```

### Two things are called "steps"

`max_steps` counts **producer** steps — backbone forward passes. `every` on an
evaluator, and `resample_dead_every`, count **optimizer** steps, and there are
far fewer of them: the buffer accumulates rows until it can release a full
block, so the run above turns 2,000 producer steps into a few dozen optimizer
steps. Setting `every: 500` on a short run means the evaluator never fires. The
run says so at the end if that happens.

`HookPoint(module="1")` refers to the second element of the `Sequential`. For transformer
models, use `layers=[...]` and let the adapter find the layer stack:

<!-- skip: downloads pythia-70m -->
```python
backbone = sf.CausalLMBackbone.from_pretrained("EleutherAI/pythia-70m", layers=[3, 5])
backbone.hook_names  # ('resid_post_3', 'resid_post_5')
```

Or let SAEFlow choose the adapter, which is the shorter road when you do not already
know whether your model is causal, an encoder, or something else:

<!-- skip: downloads pythia-70m -->
```python
backbone = sf.backbone_for("EleutherAI/pythia-70m", layers=[3, 5])
```

See [Backbones](custom-backbone.md) for what it dispatches on, and
`sf.describe_model(name)` to see the decision without downloading weights.

## Training several autoencoders at once

This is the point of the library. Add trainers; the backbone still runs once per batch:

```python
trainers = [
    sf.SAETrainer(f"k{k}", "hidden", sf.TopKSAE(256, 2048, k=k), batch_size=1024)
    for k in (16, 32, 64, 128)
]
```

Each trainer owns its own transform, loss, optimizer, and statistics. Nothing is shared
except the raw activations, and those are read-only.

## Reading the output

`summary.metrics` and the JSONL log both carry namespaced keys:

| Key | Meaning |
| --- | --- |
| `topk/loss` | Total loss for that trainer |
| `topk/loss/sum_mse` | Reconstruction term |
| `topk/l0` | Mean non-zero features per row |
| `topk/metrics/explained_variance` | Fraction of activation variance recovered |
| `topk/features/dead_fraction` | Features that have not fired within the window |
| `router/duplicates`, `router/gaps` | Delivery exactness; both must stay `0` |
| `runtime/rows_per_second` | Activation throughput |

`explained_variance` is the headline quality number and `l0` the headline sparsity
number; the two trade off against each other, and a sweep is how you find the frontier.

## Running from a config

```yaml
name: pythia-topk
seed: 0
backbone: {type: causal_lm, model: EleutherAI/pythia-70m, layers: [3], dtype: bfloat16}
data:
  type: text
  batch_size: 16
  kwargs: {dataset: NeelNanda/pile-10k, tokenizer: EleutherAI/pythia-70m, seq_len: 256}
runtime: {mode: async, queue_depth: 2, max_steps: 20000}
saes:
  - name: topk64
    hook: resid_post_3
    sae: {class: TopKSAE, expansion_factor: 16, k: 64}
    batch_size: 4096
    lr: 3.0e-4
    evaluators: [{name: metrics, every: 1000}]
logging: {console_every: 100, jsonl: true}   # add wandb: true with saeflow[wandb]
checkpoint: {every: 2000, keep_last: 3}
```

```bash
saeflow train configs/pythia_topk.yaml
saeflow train configs/pythia_topk.yaml --set saes.0.sae.k=32 --set seed=1
```

## Runnable examples

Four scripts ship under `examples/`, ordered by what they add. The first runs on
CPU in seconds and needs nothing installed beyond the package itself.

| Script | What it shows |
| --- | --- |
| `examples/01_quickstart.py` | Two autoencoders on one toy backbone -- the shape of the API. |
| `examples/02_language_model.py` | Two layers of a real language model. Needs `saeflow[transformers]` and network access. |
| `examples/03_custom_evaluator.py` | A research metric of your own, scheduled by the trainer and sandboxed from it. |
| `examples/04_dit_activations.py` | Diffusion-transformer activations, and why timestep sampling is explicit. |
| `examples/05_diffusion_pipeline.py` | A whole diffusion pipeline: hooks fire once per denoising step. `--toy` runs it on CPU. |

```bash
python examples/01_quickstart.py
```

For the configuration files these correspond to, and the full command-line
surface, see the [command line reference](../api/cli.md).

## Next

- [Core concepts](concepts.md) for the data model.
- [Sweeps and autotuning](sweeps.md) to explore hyper-parameters and throughput.
- [Distributed training](distributed.md) to scale past one GPU.
