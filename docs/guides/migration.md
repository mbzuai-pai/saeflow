# Migration guide

## Versioning policy

SAEFlow follows semantic versioning.

- **`0.x`** — the public API may evolve between minor releases. Breaking changes are
  listed in `CHANGELOG.md`.
- **`1.x` onward** — everything under `saeflow.*` is covered by a stability contract.
  Breaking changes require a major version, deprecated names survive at least one minor
  release with a `DeprecationWarning`, and a migration path is documented here.

Names under `saeflow._internal.*` are private in every version.

## Versioned formats

| Artifact | Field | Behaviour |
| --- | --- | --- |
| Checkpoint | `format_version` | reading a newer version fails with a clear message |
| Config | `schema_version` | same |
| SAE weights | `format_version` in `save_pretrained` | same |

Older artifacts stay readable within a major version. When a field is added, it gets a
default that reproduces the previous behaviour.

## Coming from a cached-activation workflow

If you currently write activations to disk and train autoencoders from the cache:

<!-- skip: the 'before' half is pseudocode for the workflow you are leaving -->
```python
# before: two phases, terabytes of intermediate storage
dump_activations(model, dataset, "acts/")
train_sae("acts/", config)

# after: one phase, no intermediate storage
backbone = sf.CausalLMBackbone.from_pretrained(model_name, layers=[12])
source = sf.TokenizedTextSource(dataset, tokenizer, batch_size=16, seq_len=256)
trainer = sf.SAETrainer("sae", "resid_post_12", sf.TopKSAE(d_model, d_model * 16, k=64))
sf.Experiment(backbone=backbone, source=source, trainers=[trainer]).fit(max_steps=20_000)
```

The parameters translate directly: the cache's shuffle buffer becomes
`buffer_capacity`, the training batch size stays the SAE's `batch_size`, and the number
of cached tokens becomes `max_steps × data.batch_size × seq_len`.

If you still want a cache — for ablations, or to share activations — `ActivationRecorder`
is a consumer like any other and can run alongside live trainers:

<!-- skip: continues the backbone and source built above -->
```python
recorder = sf.ActivationRecorder("dump", ["resid_post_12"], "acts/", rows_per_shard=2_000_000)
sf.Experiment(backbone=backbone, source=source, trainers=[trainer], consumers=[recorder])
```

## Reproducing another implementation's numbers

Porting a project onto SAEFlow raises a question that has to be answered before
anything else: does the new stack compute the same update as the old one? If it
does not, every comparison afterwards is measuring two things at once.

It is answerable exactly. Build both autoencoders, copy one's weights into the
other so initialisation is out of the picture, feed identical batches, and
compare the loss step by step. `scripts/compare_sae_diffusion.py` does this
against one reference implementation and reports the worst relative divergence.

Run against `sae-diffusion`, a TopK-with-AuxK implementation written
independently, the two agree to **2.4e-07 over 200 steps** -- float32
accumulation noise -- with the first step identical to all sixteen digits.

That holds on real activations too, not only on a synthetic cloud. On 32,768 rows
captured from SANA-Sprint's block 13 at 1024x1024:

| | Max relative loss divergence | Final explained variance |
| --- | --- | --- |
| Reconstruction only | 2.1e-07 | 0.34699714 vs 0.34699720 |
| With the auxiliary term, 3,818 features dead | 2.1e-07 | 0.3469808101654053 vs the same |

Four settings had to be matched to get there, and each is a real design choice
rather than an accident:

| What differs | The other implementation | SAEFlow's default | To match it |
| --- | --- | --- | --- |
| Gradient clipping | none | `grad_clip=1.0` | `grad_clip=None` |
| Decoder gradient | renormalise after the step | also project the parallel component out first | `project_decoder_grad=False` |
| Reconstruction | mean over every element | sum over `d_model`, mean over rows | `ReconstructionLoss("mse")` |
| Auxiliary term | mean over every element | sum over `d_model`, mean over rows | `coefficient / d_model`, `normalize=False` |
| Optimizer | `AdamW`, decay 0.01 | `adam` | `{"name": "adamw", "weight_decay": 0.01}` |

Two more are unit mismatches rather than choices, and are the easiest to get
wrong silently:

- **Dead-feature windows.** SAEFlow counts inactivity in *optimizer steps*;
  implementations following Gao et al. usually count *tokens*. Divide by the SAE
  batch size.
- **Mask cadence.** SAEFlow recomputes the dead mask every `dead_check_every`
  steps, 100 by default, because the reduction is not free. An implementation
  that recomputes every step needs `dead_check_every=1` to agree.

`grad_clip` was the one that actually cost time. With it left at its default the
divergence was 7.9e-03 by step 50 while the *first* step matched exactly --
which is the signature of a difference in the update rather than in the forward
pass, and worth recognising: if step one agrees and step two does not, stop
looking at the model.

## Deprecations

None yet. This section will list every deprecated name, the release that deprecated it,
the release that removes it, and what to use instead.
