# Core concepts

## The pipeline

```text
DataSource ─► BackboneAdapter ─► HookManager ─► ActivationBatch
                                                     │
                                              ActivationRuntime      transport, backpressure
                                                     │
                                              ActivationRouter       fan-out, delivery ledger
                        ┌────────────────────────────┼────────────────────────────┐
                        ▼                            ▼                            ▼
                   SAETrainer A                 SAETrainer B                 SAETrainer C
                        └────────────────────────────┼────────────────────────────┘
                                                     ▼
                                        Evaluators ─► Logger ─► Checkpoint
```

## ActivationBatch

The currency of the runtime. A frozen dataclass whose last dimension is always the model
width; every leading dimension is a position dimension.

<!-- skip: a field reference, not a program -->
```python
batch.values  # (batch, tokens, d_model) or (n_rows, d_model)
batch.hook_name  # which tap produced it
batch.uid  # producer sequence number, used to prove exactly-once delivery
batch.sample_ids  # global dataset index per sample
batch.token_ids  # token ids, for language models
batch.attention_mask  # 1 for real positions, 0 for padding
batch.timesteps  # diffusion timestep per sample
batch.spatial_shape  # patch grid, for image models
```

Provenance survives transforms, so a feature can be traced back to the input that
produced it. `flatten()` collapses positions into rows and broadcasts sample-level
provenance; `valid_rows()` additionally drops padding.

!!! warning "Batches are read-only"
    The same tensor object is handed to every consumer subscribed to a hook. Never
    apply an in-place operation to `batch.values`. Run with `SAEFLOW_STRICT=1` (or
    `sf.set_strict(True)`) during development and the router will checksum the buffer
    around every delivery and tell you exactly which consumer misbehaved.

## Consumers

The router knows nothing about autoencoders. It knows about `ActivationConsumer`:

<!-- skip: the protocol as declared, for reference -->
```python
class ActivationConsumer(Protocol):
    name: str
    hook_names: Sequence[str]

    def consume(self, batch: ActivationBatch) -> None: ...
    def on_stream_start(self, info: StreamInfo) -> None: ...
    def on_stream_end(self) -> None: ...
```

`SAETrainer` is one implementation; `ActivationRecorder` (write to disk) and
`CollectingConsumer` (keep in memory) are others, and a probe trainer or transcoder
trainer would be more.

## Transforms belong to the consumer

Two autoencoders reading the same hook can normalise differently, cast to different
dtypes, and select different tokens:

```python
import saeflow as sf

sae_a = sf.TopKSAE(64, 256, k=8)
sae_b = sf.VanillaSAE(64, 256)
sf.SAETrainer("a", "resid", sae_a, transform=[{"name": "select_valid_tokens", "drop_first": 1}])
sf.SAETrainer("b", "resid", sae_b, transform=[{"name": "scale_to_unit_norm"}])
```

Transforms are `nn.Module`s, so their running statistics are checkpointed with the rest
of the trainer.

## The activation buffer

Between the router and the optimizer sits a buffer that re-chunks the row stream into
fixed-size microbatches. Its output depends **only** on the row stream and its own
configuration — never on how the producer happened to batch the input.

That is the property that makes autotuning safe: the tuner can change the backbone batch
size to maximise throughput, and the autoencoder still sees the same rows, in the same
order, in the same microbatches.

## Architectural invariants

1. The backbone only produces raw activations.
2. The router understands `ActivationConsumer`, never `SAE`.
3. Routed batches are logically immutable.
4. Transforms belong to the consumer, not the router.
5. One consumer's transform cannot affect another's.
6. The runtime owns transport and lifetime; it never optimizes.
7. The trainer owns optimization; it never routes.
8. Evaluators never mutate training state.
9. Autotuning changes execution strategy, never training semantics.

## Metric versus Evaluator

A **`Metric`** turns tensors into numbers. It has no schedule, no side effects, and no
opinion about when it runs.

An **`Evaluator`** decides *when* to measure and *on what data*. It may call metrics, or
compute something entirely custom:

```python
@sf.evaluator(every=10_000, requires_backbone=True)
def semantic_coherence(ctx: sf.EvalContext) -> dict[str, float]:
    return {"coherence": ...}
```

Evaluators run under `no_grad` with the module's training mode and RNG state restored
afterwards, and an evaluator that raises produces a failed `EvaluationReport` instead of
ending the run.

## Feature statistics

Dead-feature detection needs a running history, and recomputing it by re-walking the
activation stream would be ruinous. `FeatureStatistics` maintains firing counts,
activation moments, and last-active steps incrementally in `O(d_sae)` memory, updated
from tensors the training step already produced.

## Choosing the numbers

`k`, expansion factor, learning rate, and how long to run are the four decisions
nobody can make for you, and the usual advice is folklore. Here is a measurement
instead: pythia-70m at `resid_post_3`, 200,000 real activation rows from the
Pile, 400 optimizer steps at batch 4096, one variable moved at a time.

Read it for the *shape*, not for defaults. The numbers move with the model, the
layer, and the run length -- but the shapes below are the ones to expect.

### `k` -- how many features may fire

| `k` | Explained variance | Features that never fired |
| --- | --- | --- |
| 8 | 0.835 | 65% |
| 16 | 0.858 | 40% |
| 32 | 0.872 | 22% |
| 64 | 0.882 | 11% |
| 128 | 0.909 | 6.5% |

Reconstruction improves monotonically with `k`, and so does feature use -- a
small `k` starves most of the dictionary. But `k` *is* the sparsity you are
buying: at `k=128` out of 4096 features you have a denser code and an easier
reconstruction, which is not obviously the more interpretable object. Pick `k`
from the sparsity you want and read explained variance as the price.

### Expansion factor -- how large the dictionary is

| Expansion | `d_sae` | Explained variance | Never fired |
| --- | --- | --- | --- |
| 2 | 1024 | 0.855 | 4.2% |
| 4 | 2048 | 0.866 | 10% |
| **8** | **4096** | **0.872** | 22% |
| 16 | 8192 | 0.867 | 41% |
| 32 | 16384 | 0.867 | 55% |

This is the one worth internalising: **explained variance peaks and then stops.**
Past 8x, doubling the dictionary bought nothing measurable and doubled the dead
features -- 16x and 32x are within 0.0002 of each other, and cost 2x and 4x the
compute. Expansion is not a dial that trades compute for quality past some point;
it just stops. Find your model's point with a short sweep before committing to a
long run at 32x.

### Learning rate

| Learning rate | Explained variance | Never fired |
| --- | --- | --- |
| 1e-4 | 0.792 | 7% |
| 3e-4 | 0.858 | 6% |
| **1e-3** | **0.872** | 22% |
| 3e-3 | 0.839 | 65% |

The best reconstruction and the best feature use are not at the same place. 1e-3
reconstructs best; 3e-4 reconstructs nearly as well with a third of the dead
features. 3e-3 is past the edge -- reconstruction *falls* and two thirds of the
dictionary is dead, which is what too-high looks like here rather than a
divergence you would notice from the loss alone.

Start at 3e-4 with a warm-up, and treat a jump in dead features as the signal
that you have gone too far.

### How long

Long enough that the dead-feature count has stopped moving. The 400 steps above
are short, and short runs *overstate* death -- a feature that has not fired yet
is not the same as one that never will. Watch `dead_feature_fraction` rather than
the loss: the loss keeps drifting down long after the dictionary has settled.

For scale, the runs in [Benchmarks](benchmarks.md) reach explained variance 0.95
on a language model and 0.98 on a diffusion transformer's early block after a few
thousand steps at batch 4096 -- roughly 10 to 30 million activation rows.

### A shape that means something is wrong

Explained variance high *and* most features never firing means the dictionary
collapsed onto a few directions that happen to span the data. Lower the learning
rate or the expansion factor; a larger `k` will paper over it in the metric
without fixing it.

