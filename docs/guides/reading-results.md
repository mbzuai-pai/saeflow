# Reading your results

A run emits about fifty numbers. This page says which ones answer a question you
actually have, and — more usefully — which combinations mean something is wrong.

Every key is namespaced. `topk/loss` is the loss of the trainer named `topk`;
`router/topk/batches` is how many batches that trainer received. If you have
three autoencoders you get three of each.

## The four numbers to look at first

| Key | What it says | Healthy |
| --- | --- | --- |
| `<name>/metrics/explained_variance` | fraction of activation variance the reconstruction captures | rises quickly, then creeps; 0.8–0.95 is typical for a well-sized dictionary |
| `<name>/l0` | average features active per row | should sit at your `k` for TopK; for ReLU/JumpReLU it is the thing your sparsity penalty is steering |
| `<name>/metrics/dead_feature_fraction` | features that have not fired within `dead_feature_window` steps | under ~0.05 late in training |
| `runtime/rows_per_second` | end-to-end throughput | flat; a slow decline means a leak, a sawtooth means checkpoint stalls |

Explained variance alone is not evidence of a good dictionary. A dictionary that
copies the input through a few high-norm features scores well and has learned
nothing. Read it alongside `l0` and `dead_feature_fraction`: high variance *at
the L0 you asked for* with few dead features is the claim worth making.

## Does the reconstruction matter to the model?

Reconstruction error is measured in activation space, and activation space is
not where the model lives. `LossRecoveredEvaluator` answers the question
directly — it splices the reconstruction into a real forward pass:

| Key | Meaning |
| --- | --- |
| `loss_recovered` | `(ablated − reconstructed) / (ablated − clean)`; 1.0 means the model cannot tell |
| `loss_clean` | the model untouched |
| `loss_reconstructed` | with the SAE output spliced in |
| `loss_ablated` | with the layer ablated |

Check `loss_ablated` before trusting the ratio. If ablating the layer barely
moves the loss, the denominator is small and `loss_recovered` is noise dressed
as a percentage — the layer did not matter, so repairing it cannot either.

If ablation does not increase the loss at all, `loss_recovered` is `NaN` and the
run logs why. That is not a bug in your autoencoder: it means the comparison has
no denominator, usually because the evaluation batches are text the model
handles badly, or because this input does not route through the layer you
tapped. Read the three raw losses and fix the batches.

### What the four numbers look like when it is working

Pythia-70m at `resid_post_3`, a TopK autoencoder given only 24 optimizer steps,
evaluated on real text from the Pile:

| Baseline | `loss_clean` | `loss_ablated` | `loss_reconstructed` | `loss_recovered` |
| --- | --- | --- | --- | --- |
| `zero_ablate` | 3.34 | 21.91 | 16.57 | **0.288** |
| `mean_ablate` | 2.85 | 7.55 | 9.28 | **−0.370** |

Two things to take from it. Zero-ablation moves the loss by 18.6 nats and
mean-ablation by 4.7, so the choice of baseline changes the denominator by a
factor of four — a `loss_recovered` quoted without its baseline says very little.
And the second row is **negative**, which is legitimate and worth recognising:
splicing this autoencoder's output in was *worse* than replacing the layer with
its batch mean. That is what an undertrained dictionary looks like, and 24 steps
is undertrained. It is not an error, so nothing warns; the number is the warning.

## Combinations that mean something is wrong

**High explained variance, `l0` far above `k`.** Only possible if your loss is
not the one you think it is. Check `<name>/loss/...` — the terms are itemised.

**`dead_feature_fraction` climbing.** The dictionary is collapsing onto a subset.
Lower the sparsity coefficient, turn on `resample_dead_every`, or warm the
coefficient up (`{"name": "linear", "start": 0, "end": 5, "steps": 5000}`);
applying the full penalty from step 0 kills features before the decoder has
learned anything.

**`never_fired_fraction` stuck at its initial value while `dead_feature_fraction`
is 0.** A feature that has *never* fired is not counted dead until
`dead_feature_window` steps have elapsed, and that window defaults to 10,000.
Early in a run the two disagree; that is the window, not the dictionary.

**`features/nonfinite_excluded` above zero.** Non-finite activations reached the
statistics and were excluded. The run has diverged; the numbers after that point
describe a different model than the one you configured.

**`profile/backbone/utilization` near 1.0 with low `rows_per_second`.** The
backbone is the bottleneck, which is the case SAEFlow is built for — add
autoencoders, they are nearly free. If instead `profile/sae/utilization` is near
1.0, the autoencoders are the bottleneck and sharded placement will help more
than a bigger batch.

**`router/duplicates` or `router/gaps` non-zero.** Stop. The delivery ledger has
detected that an autoencoder did not see the stream exactly once. This should be
impossible; please open an issue with the config.

## What the ledger does and does not prove

`router/duplicates == 0` and `router/gaps == 0` mean that *on this rank*, every
subscribed consumer received a contiguous uid sequence. That is a strong
statement about the fan-out and a weak one about the data: it cannot see whether
this rank read the shard it was supposed to. The equivalence you get from
`tests/distributed/` covers that separately.

## Where the numbers live

- **Console** — a line every `logging.console_every` steps.
- **`metrics.jsonl`** in the run directory — one JSON object per emission, which
  is the file to load into pandas.
- **W&B** — the same keys, when `logging.wandb` is configured.
- **`RunSummary`** — returned by `fit()`, and the final values are in
  `summary.metrics`.

```python
import json
from pathlib import Path

path = Path("runs/my-run/metrics.jsonl")
rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
final = rows[-1] if rows else {}
print(final.get("topk/metrics/explained_variance", "no metrics yet"))
```

Not every emission carries every key: evaluator metrics only appear once the first
evaluation has run, and the file opens with a config record. Filter before you
aggregate, or a mean silently averages the rows that happen to have the column:

<!-- skip: needs pandas and a finished run -->
```python
import pandas as pd

frame = pd.read_json("runs/my-run/metrics.jsonl", lines=True)
frame = frame[frame["event"] == "metrics"]  # drop the leading config record
series = frame.dropna(subset=["topk/metrics/explained_variance"])
series.plot(x="runtime/steps", y="topk/metrics/explained_variance")
```
