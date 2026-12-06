# Custom evaluators

## The decorator

```python
import saeflow as sf


@sf.evaluator(every=10_000)
def feature_entropy(ctx: sf.EvalContext) -> dict[str, float]:
    rate = ctx.stats.firing_rate()
    probs = rate / rate.sum().clamp_min(1e-12)
    return {"entropy": float(-(probs * probs.clamp_min(1e-12).log()).sum())}
```

Attach it in Python:

```python
sae = sf.TopKSAE(64, 256, k=8)
sf.SAETrainer("sae", "resid", sae, evaluators=[feature_entropy])
```

Or, when building from a config file:

<!-- skip: needs a config file on disk -->
```python
# The key is the trainer name from the config, and a name that matches
# nothing is now an error rather than a silently ignored entry.
sf.Experiment.from_config(config, extra_evaluators={"topk64": [feature_entropy]})
```

## What the context carries

<!-- skip: a field reference, not a program -->
```python
ctx.sae  # the autoencoder, in eval mode
ctx.stats  # running feature statistics (reduced across ranks)
ctx.batches  # activation rows to evaluate on
ctx.step  # current optimizer step
ctx.trainer  # the owning trainer -- read-only
ctx.backbone  # the backbone, when the experiment provides one
ctx.transform  # the trainer's input transform
```

Evaluators needing the backbone declare it and are skipped with a clear message rather
than crashing when it is unavailable:

```python
@sf.evaluator(every=50_000, requires_backbone=True)
def loss_recovered(ctx: sf.EvalContext) -> dict[str, float]:
    """Cross-entropy recovered when the SAE reconstruction is spliced back in."""
    ...
```

## Where the batches come from

Each trainer keeps a bounded reservoir of recent activation rows, updated every
`log_every` steps. Rows are **copied** into it, never diverted from training, so turning
evaluation on or off cannot change what the autoencoder learns.

!!! note "It is a monitor set, not a holdout"
    The reservoir is drawn from the same stream the SAE trains on. It tracks
    reconstruction quality over time faithfully, but it is not a generalisation estimate.
    For a true holdout, build the `EvalContext` yourself with your own batches.

```python
sf.SAETrainer("sae", "resid", sae, holdout=sf.EvalHoldout(capacity=65_536, every=100))
sf.SAETrainer("sae", "resid", sae, holdout=False)  # model-level metrics only
```

## Isolation guarantees

Evaluation cannot change training results, and this is enforced rather than assumed:

- gradients are disabled;
- the module's training mode is restored afterwards;
- RNG state is saved and restored, so an evaluator that samples does not shift the
  training random stream;
- in strict mode, the SAE's parameters are checksummed before and after, and a mutation
  is reported as a failure;
- an exception becomes a failed `EvaluationReport` — training continues.

<!-- skip: reads the summary returned by a completed run -->
```python
for name, reports in summary.reports.items():
    for report in reports:
        if not report.ok:
            print(f"{name}/{report.name}: {report.error}")
```

## Loss recovered: does the reconstruction matter to the model?

Reconstruction error says how close the autoencoder gets in activation space. It does not
say whether the difference *matters*, and the two come apart routinely — a dictionary can
shave a few percent off MSE while destroying the feature the next layer reads.

`LossRecoveredEvaluator` answers the question directly. It runs the backbone three ways at
the tapped layer — untouched, with the reconstruction spliced in, and with the layer
ablated — and reports how much of the ablation's damage the reconstruction repairs:

```python
import torch

ids = torch.randint(0, 1000, (16, 32))
eval_batches = [{"input_ids": ids[:8]}, {"input_ids": ids[8:16]}]

trainer = sf.SAETrainer(
    "topk",
    "resid_post_8",
    sae,
    evaluators=[sf.LossRecoveredEvaluator(eval_batches, every=5000)],
)
```

It reports the ratio plus the three losses behind it, because the ratio alone hides
whether the layer mattered at all:

| Key | Meaning |
| --- | --- |
| `loss_recovered` | `(ablated − reconstructed) / (ablated − clean)`. 1.0 = the model cannot tell. |
| `loss_clean` | the model untouched |
| `loss_reconstructed` | with the SAE output spliced in |
| `loss_ablated` | with the layer mean-ablated |
| `loss_delta` | `reconstructed − clean`, in nats |

Measured on Qwen2-0.5B, layer 8, with mean-ablation costing 1.42 → 5.56 nats:

| Autoencoder | `loss_recovered` |
| --- | ---: |
| identity (reconstructs exactly) | 1.000 |
| untrained | −1.86 |
| after 30 optimizer steps | 0.690 |

A negative score is meaningful: an untrained dictionary is **worse than deleting the
layer**. And when ablation costs nothing, the ratio is noise over noise, so it is reported
as `NaN` rather than a number someone might plot.

!!! note "Requires a backbone"
    This is the one evaluator that runs the model, so it declares
    `requires_backbone=True` and costs three forward passes per batch. Give it a handful
    of batches and a long `every`.

### Choosing the baseline

The default is `mean_ablate` — "what if this layer carried no input-dependent
information". `zero_ablate` is available but overstates importance, because zero is far
outside the activation distribution and the damage it does is partly the shock of an
off-distribution input. Pass any callable to use your own.

### Intervening directly

The same mechanism is available on its own, for ablation studies and steering:

```python
from torch import nn

model = nn.Sequential(nn.Linear(16, 16), nn.ReLU())
backbone = sf.GenericBackbone(model, [sf.HookPoint(name="resid_post_8", module="0")])
batch = torch.randn(4, 16)
direction = torch.randn(16)

manager = sf.InterventionManager(backbone.model, backbone.hook_points)

with manager.apply({"resid_post_8": sf.zero_ablate}):
    ablated = backbone.run_model(batch)

with manager.apply({"resid_post_8": lambda a: a + 3.0 * direction}):
    steered = backbone.run_model(batch)
```

If your trainer uses a normalising transform, map the reconstruction back out of it with
`transform.invert_values(...)` before splicing — otherwise the model receives activations
at the wrong scale. `LossRecoveredEvaluator` does this for you.

## Built-in metrics

`reconstruction_mse`, `normalized_reconstruction_error`, `explained_variance`,
`cosine_reconstruction`, `l0`, `l1`, `dead_feature_fraction`, `activation_frequency`,
`decoder_cosine_similarity`, `feature_orthogonality`.

Select a subset when the full set is more than you need:

```python
sf.MetricEvaluator(["explained_variance", "l0", "dead_feature_fraction"], every=1000)
```
