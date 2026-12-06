# SAEFlow

Streaming-first, activation-centric, distributed sparse-autoencoder training.

One expensive backbone forward pass produces raw activations. Those activations are
fanned out to many independent sparse autoencoders that train on the fly, on one GPU or
on many, with no activation cache on disk.

<!-- skip: downloads pythia-70m and pile-10k, then trains 20k steps -->
```python
import saeflow as sf

backbone = sf.CausalLMBackbone.from_pretrained("EleutherAI/pythia-70m", layers=[3, 5])
source = sf.TokenizedTextSource(
    "NeelNanda/pile-10k", "EleutherAI/pythia-70m", batch_size=16, seq_len=256
)
trainers = [
    sf.SAETrainer("topk64", "resid_post_3", sf.TopKSAE(512, 8192, k=64)),
    sf.SAETrainer("topk32", "resid_post_3", sf.TopKSAE(512, 8192, k=32)),
    sf.SAETrainer("relu_l5", "resid_post_5", sf.VanillaSAE(512, 8192)),
]

with sf.Experiment(backbone=backbone, source=source, trainers=trainers) as run:
    summary = run.fit(max_steps=20_000)
```

## What it guarantees

| Guarantee | Mechanism | Scope |
| --- | --- | --- |
| Exactly-once delivery | [`DeliveryLedger`][saeflow.activation.ledger.DeliveryLedger] tracks per-`(consumer, hook)` uid progress; an early stop routes the in-flight queue rather than dropping it | Per rank |
| Consumer isolation | Frozen batches; strict mode fingerprints the shared buffer around every delivery | Detection; `copy_mode="clone"` prevents |
| Tuning cannot change results | The buffer re-chunks rows independently of producer batching, and stateful transforms accumulate exactly-additive statistics | Bitwise, for `AutoTuner.SAFE_KEYS` |
| Exact resume | Optimizer moments, statistics, pending rows, stream position, shard phase, ledger, and RNG all checkpointed | Same world size and buffer geometry |
| Multi-GPU ≡ single-GPU | Gradients averaged before projection and clipping; ranks agree on a step count before stepping | Three exceptions, one of them the default for TopK — see [Distributed training](guides/distributed.md) |
| Evaluation cannot break training | `no_grad`, RNG isolation, a frozen transform, and a fingerprint over parameters, buffers, transform state and feature counters | Detected and fatal, not reverted |

Each row is covered by a test in `tests/`, and the cases that once falsified these rows
are in `tests/regression/test_adversarial_review.py`.

## Where to go next

- **[Getting started](guides/getting-started.md)** — install, first run, reading the metrics.
- **[Core concepts](guides/concepts.md)** — the data model and the nine architectural invariants.
- **[Distributed training](guides/distributed.md)** — replicated versus sharded, and when to use which.
- **[API reference](api/index.md)** — every public name.
