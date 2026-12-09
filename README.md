# SAEFlow

**Streaming-first, activation-centric, distributed sparse-autoencoder training.**

One expensive backbone forward pass produces raw activations. Those activations are
fanned out to many independent sparse autoencoders that train **on the fly** — on one
GPU or on many — with no activation cache on disk.

<!-- skip: downloads pythia-70m and pile-10k, then trains 20k steps -->
```python
import torch
import saeflow as sf

backbone = sf.CausalLMBackbone.from_pretrained("EleutherAI/pythia-70m", layers=[3, 5])
source = sf.TokenizedTextSource(
    "NeelNanda/pile-10k", "EleutherAI/pythia-70m", batch_size=16, seq_len=256
)

trainers = [
    sf.SAETrainer("topk64_l3", "resid_post_3", sf.TopKSAE(512, 8192, k=64)),
    sf.SAETrainer("topk32_l3", "resid_post_3", sf.TopKSAE(512, 8192, k=32)),
    sf.SAETrainer("relu_l5", "resid_post_5", sf.VanillaSAE(512, 8192)),
]

with sf.Experiment(backbone=backbone, source=source, trainers=trainers) as run:
    summary = run.fit(max_steps=20_000)
print(summary.summary())
```

Three autoencoders, two layers, **one** forward pass per batch.

On a single MI210, eight autoencoders sharing a 24-layer / d_model-2048 backbone reach
**2.74× the trained-activations-per-second** of one autoencoder alone. The benefit
scales with how much of a step the backbone occupies — with a backbone cheaper than a
single autoencoder the same eight reach only 1.26×. [Full numbers and the reasoning](docs/guides/benchmarks.md#measured-one-mi210-rocm-722).

---

## Why

Caching activations to disk is the usual way to train several SAEs on one model, and it
is expensive in the two resources that actually bind: storage (terabytes for a
mid-sized corpus) and time (a full write/read cycle before the first optimizer step).
Recomputing the backbone once per autoencoder is worse.

SAEFlow keeps activations in memory and routes them. The design commitment is that
**the fan-out cannot change what any autoencoder learns**:

| Guarantee | How it is enforced | Scope |
| --- | --- | --- |
| Every activation reaches every subscribed consumer **exactly once** | `DeliveryLedger` tracks per-`(consumer, hook)` uid progress and raises on a gap or a repeat. An early stop routes the in-flight queue rather than discarding it | Per rank. The ledger checks each rank's own uid sequence; it cannot see a rank reading the wrong shard |
| One consumer cannot corrupt another's activations | Batches are frozen; strict mode fingerprints the shared buffer around every delivery with a position-weighted form that a row swap cannot preserve | Detection, not prevention. `copy_mode="clone"` prevents it outright |
| Throughput tuning cannot change results | The activation buffer re-chunks rows independently of producer batching, and the stateful transforms accumulate exactly-additive statistics rather than a per-batch EMA | Bitwise, for every knob in `AutoTuner.SAFE_KEYS` |
| A resumed run continues the interrupted stream | Checkpoints carry optimizer moments, feature statistics, pending buffer rows, the data position, the shard phase, the delivery ledger, and every RNG stream | Same world size and same buffer geometry; a change to either is warned about, not silently absorbed |
| Multi-GPU matches single-GPU | Gradients are averaged before projection and clipping, so `W` ranks × batch `B` ≡ 1 rank × batch `W·B`. Ranks agree on their step count before stepping, so a row-dropping transform cannot desynchronise them | **Three exceptions**, one of them the default for TopK — see [Distributed training](docs/guides/distributed.md) |
| A failing or misbehaving evaluator cannot corrupt training | Evaluators run under `no_grad` with RNG isolation and the SAE *and* transform in eval mode; exceptions become reports. Parameters, buffers, transform statistics, and feature counters are fingerprinted around every evaluator, on the failure path too, and a change stops the run | Detected and fatal, not reverted |

Every row is covered by a test, and every row that names a limit is covered by a test
that demonstrates the limit. Where a guarantee was found to be false during review, the
failing case is now in [`tests/regression/test_adversarial_review.py`](tests/regression/test_adversarial_review.py).

---

## Install

```bash
pip install "saeflow @ git+https://github.com/mbzuai-pai/saeflow"
```

Optional extras: `saeflow[transformers]` for language-model backbones and text data,
`saeflow[diffusers]` for diffusion transformers, `saeflow[wandb]` for W&B logging,
`saeflow[all]` for everything.

From source:

```bash
git clone https://github.com/mbzuai-pai/saeflow
cd saeflow && make install-dev
```

Requires Python ≥ 3.11 and PyTorch ≥ 2.4. CUDA and ROCm are both supported.

---

## Architecture

```text
DataSource ─► BackboneAdapter ─► HookManager ─► ActivationBatch
                                                     │
                                              ActivationRuntime      (transport, backpressure)
                                                     │
                                              ActivationRouter       (fan-out, delivery ledger)
                        ┌────────────────────────────┼────────────────────────────┐
                        ▼                            ▼                            ▼
                   SAETrainer A                 SAETrainer B                 SAETrainer C
                 transform → SAE              transform → SAE              transform → SAE
                 → loss → optimizer           → loss → optimizer           → loss → optimizer
                 → FeatureStatistics          → FeatureStatistics          → FeatureStatistics
                        └────────────────────────────┼────────────────────────────┘
                                                     ▼
                                        Evaluators ─► Logger ─► Checkpoint
```

The invariants that hold this together:

1. The backbone only produces raw activations.
2. The router understands `ActivationConsumer`, never `SAE`.
3. Routed batches are logically immutable.
4. Transforms belong to the consumer, not the router.
5. One consumer's transform cannot affect another's.
6. The runtime owns transport and lifetime; it never optimizes.
7. The trainer owns optimization; it never routes.
8. Evaluators never mutate training state.
9. Autotuning changes execution strategy, never training semantics.

---

## Distributed

Two independent parallel dimensions, chosen per run:

**Replicated** — every rank runs a backbone over its own data shard and hosts every
autoencoder; gradients are averaged. Scales activation production linearly. Semantically
identical to a single-rank run at `world_size ×` the batch size.

**Sharded** — one rank runs the backbone and broadcasts activations; the autoencoders are
partitioned across the remaining ranks, each owning its trainers outright. No gradient
synchronisation. Semantically identical to a single-rank run at the *same* batch size.
This is the mode for "one expensive backbone, many autoencoders".

```bash
torchrun --nproc_per_node=8 -m saeflow.cli.main train configs/pythia_topk.yaml
```

`--parallel-mode auto` picks by comparing the number of autoencoders to the world size.

---

## Configuration and sweeps

```yaml
name: pythia-topk
seed: 0
backbone:
  type: causal_lm
  model: EleutherAI/pythia-70m
  layers: [3, 5]
  dtype: bfloat16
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
```

```bash
saeflow train  configs/pythia_topk.yaml --set saes.0.sae.k=32
saeflow sweep  configs/sweep_k.yaml --index $SLURM_ARRAY_TASK_ID
saeflow autotune configs/pythia_topk.yaml --write configs/tuned.yaml
saeflow info
```

A sweep member is an ordinary run — there is no separate sweep code path.

---

## Extending

Custom backbone, autoencoder, and evaluator are all one class or one function:

```python
import torch

import saeflow as sf


class MyBackbone(sf.BaseBackbone):
    def run_model(self, batch):
        return self.model(batch["x"])


@sf.SAE_REGISTRY.register("mysae")
class MySAE(sf.SAE):
    def activate(self, pre):
        return torch.relu(pre) ** 2, {}


@sf.evaluator(every=10_000, requires_backbone=True)
def downstream_loss(ctx: sf.EvalContext) -> dict[str, float]:
    return {"ce_recovered": 0.0}
```

See [`docs/guides/`](docs/guides/) for the full walkthroughs.

---

## Development

```bash
make install-dev   # editable install + pre-commit hooks
make test          # full CPU suite
make lint          # ruff format --check + ruff check
make typecheck     # pyright over the public package
make bench         # throughput benchmarks
```

The test suite covers the eight invariants in the testing contract, including
multi-process gradient equivalence (gloo, CPU) and fixed-seed numerical regression.

---

## Versioning

Semantic versioning. `0.x` may evolve the public API; from `1.0` everything under
`saeflow.*` is covered by a stability contract, deprecations span at least one minor
release, and old checkpoints and configs stay readable via their `format_version` /
`schema_version` fields. Names under `saeflow._internal.*` are private.

## License

[PolyForm Noncommercial License 1.0.0](LICENSE), for non-commercial use; copyright 2026 Jiahao Zhang and Shiyu Jiang.

<!-- riboloop:citation (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
## Citation

SAEFlow was built for the RiboLoop project. If it helps your work, please cite the RiboLoop paper ([arXiv:2612.12434](https://arxiv.org/abs/2612.12434)):

```bibtex
@misc{zhang2026riboloop,
  title         = {RiboLoop: A parameter-efficient and interpretable RNA foundation Model},
  author        = {Jiahao Zhang and Shiyu Jiang and Xinyue Xu and Jiayuan Ding and Hao Wang and Mohsen Guizani and Fakhreddine Karray and Le Song and Chenglong Li and Adrian Weller and Yanjun Li and Lijie Hu},
  year          = {2026},
  eprint        = {2612.12434},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.BM},
  url           = {https://arxiv.org/abs/2612.12434}
}
```

<!-- /riboloop:citation -->

<!-- riboloop:resources (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
## Used in RiboLoop

SAEFlow is general infrastructure for sparse-autoencoder training. The sparse autoencoders of the RiboLoop RNA foundation models were trained with it, through [RiboLoop-SAE](https://github.com/mbzuai-pai/RiboLoop-SAE).

| Resource | Where |
|---|---|
| Project page | [pa-interp.github.io/riboloop](https://pa-interp.github.io/riboloop/) |
| Demo | [riboloop-demo.hf.space](https://riboloop-demo.hf.space) |
| Paper | [arXiv:2612.12434](https://arxiv.org/abs/2612.12434) |
| Code | [RiboLoop](https://github.com/mbzuai-pai/RiboLoop) (models and inference) · [RiboLoop-Bench](https://github.com/mbzuai-pai/RiboLoop-Bench) (benchmarks) · [RiboLoop-SAE](https://github.com/mbzuai-pai/RiboLoop-SAE) (sparse autoencoders) · [SAEFlow](https://github.com/mbzuai-pai/saeflow) (general SAE training) |
| Models | [Foundation models](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-foundation-models-6b0728d48b18b4207d600c42) · [Sparse autoencoders](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-sparse-autoencoders-6b0728d5ab380775445fd420) · [Trained heads](https://huggingface.co/mbzuai-pai-lab/RiboLoop-Heads) |
| Datasets | [Benchmark datasets](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-benchmark-datasets-6b0728d955f90e6d55059fa3) · [SAE sequences and concepts](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-sae-datasets-6b0728db37477c9c532573ce) |

<!-- /riboloop:resources -->
