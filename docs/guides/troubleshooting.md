# Troubleshooting

Failures SAEFlow can produce, what each one means, and the fix. Every error
message here is one the library actually raises; searching this page for the
text of your traceback should land you in the right section.

## The run trains nothing

> `trainer 'topk' took no optimizer steps: it saw 10240 row(s) but needs 32768
> before the buffer releases a block.`

The activation buffer holds rows until it can release a full shuffled block, and
`buffer_capacity` defaults to a size tuned for long runs. A short run — a smoke
test, a small corpus — never reaches it.

Lower `buffer_capacity`, or set `shuffle_buffer=False`, which drops the release
threshold to one microbatch. Do not lower it silently for a real run: the
shuffle is what stops consecutive microbatches being correlated.

## Nothing was captured

> `hook(s) ['resid_post_8'] never fired during the forward pass; the module may
> be unused for this input, or wrapped by a compiled/traced graph`

The hook is attached to a module the forward pass did not reach. Three usual
causes: the layer index is past the end of the stack, the model routes around
that module for this input (a mixture-of-experts branch, a conditional), or the
module is inside a `torch.compile` region whose graph does not call it directly.

Print `backbone.hook_points` and check the module paths against
`dict(model.named_modules())`.

> `hook(s) ['resid_post_8'] have no subscribers; the backbone will pay for them
> anyway`

Only a warning. You are capturing a hook no trainer subscribes to, which costs
memory traffic for nothing. In sharded mode on the producer rank this is
expected — that rank hosts the backbone and no trainers.

## Shapes disagree

> `trainer 'topk': transform produced width 7, but the SAE expects 4`

The activation width reaching the autoencoder is not what it was built for.
Usually the transform is at fault, and usually because the capture is not the
tensor you think it is.

For a 4-D convolutional capture, declare which axis is the channel dimension —
`HookPoint(name=..., module=..., channel_dim=1)`. Without it the last dimension
is taken as the model width, and for `(batch, channels, height, width)` that is
the image width, which will train something meaningless rather than raise.

## Resume refuses to start

> `ActivationLossError: activation stream is not exact: 0 duplicate(s), 10
> missing batch(es)`

The delivery ledger has found that the producer's position and the recorded
deliveries disagree. This is the library catching itself; please open an issue
with the config and the checkpoint's `meta.json`.

> `checkpoint was written with world_size=8, but this job has 4`

Resuming at a different world size would change the data stream, so it is
refused rather than silently reinterpreted. Resume with the original size, or
start a fresh run.

> `activation buffer geometry changed since the checkpoint (batch_size: 64 ->
> 32); the resumed run will group rows into microbatches differently`

A warning, not an error. You changed `batch_size`, `buffer_capacity`,
`shuffle_buffer`, or `buffer_seed` between runs. The resumed run is a legitimate
new experiment, but it is not a bit-exact continuation of the old one.

> `checkpoint has no state for trainer 'topk'; starting it fresh`

The autoencoder in your config was not in the checkpoint. Either you renamed it
— trainer names are the checkpoint keys — or the checkpoint predates the fix for
sharded checkpoints, which wrote no trainer state at all. Check
`meta.json`'s `trainers` list.

## Distributed runs hang

A run that sits with no output for minutes and then reports a collective
timeout is almost always ranks disagreeing about how many collectives to call.

The two cases SAEFlow handles for you: replicas taking different numbers of
optimizer steps because a transform drops a data-dependent number of rows, and
a preemption signal reaching only some ranks. If you hit a hang anyway, the
likely cause is a custom evaluator or callback that runs a collective on some
ranks and not others — `global_stats()` is collective, so calling it inside
`if trainer.step % n == 0` desynchronises the moment the step counts differ.

Set `SAEFLOW_LOG_LEVEL=DEBUG` and compare the last line from each rank; the one
that got furthest is the one waiting.

## Evaluation stops the run

> `EvaluationError: evaluator 'my_eval' changed the training state — parameters,
> buffers, transform statistics, or feature counters.`

An evaluator wrote to something it was given read-only. The context is shared
with training, not copied: `ctx.sae` is the model being trained, `ctx.stats` is
the live counter feeding dead-feature detection, and `ctx.transform` holds the
normalisation applied to every subsequent row.

Copy before you modify — `ctx.sae.W_dec.detach().clone()` — and use
`torch.no_grad()` plus a temporary module if you need to run a modified version.

The run stops rather than continuing, because continuing means checkpointing a
corrupted model and publishing metrics measured from it.

## Configuration is rejected

> `autotune cannot search ['optimizer.lr']: those change training semantics.`

The tuner only searches knobs that provably cannot change results. Learning
rate, batch composition, and architecture are not among them — sweep those with
`saeflow sweep`, which is for exactly this and records each configuration
separately.

> `not autotuning ['data.batch_size']: a stateful transform (ScaleToUnitNorm)
> makes it change training results`

A warning. Your transform estimates a running normalisation, so the estimate
applied to a row depends on how many rows preceded it — which means regrouping
the rows into different producer batches moves the early scaling. The tuner
drops that knob and keeps the rest.

> `batch_size=32 exceeds the 8 available sample(s) and drop_last=True, so no
> batch can ever be produced`

Exactly what it says. Earlier versions spun at 100% CPU forever instead.

## Performance is worse than expected

Start with `profile/backbone/utilization` and `profile/sae/utilization`; see
[Reading your results](reading-results.md).

Two settings dominate everything else:

- **`runtime.copy_mode`.** `share` is fastest and correct as long as no consumer
  writes to its input. `clone` is safe unconditionally at the cost of one copy
  per consumer. `checked` shares but fingerprints the buffer around every
  delivery — use it while developing a custom consumer, not in production.
- **`runtime.mode`.** `async` overlaps the backbone forward with autoencoder
  training and is what you want when the backbone is expensive. `sync` is
  deterministic and easier to debug.

Both are in the autotuner's search space, so `saeflow autotune` will pick them for
your hardware. It cannot change your results — that is the point of the
allowlist.

## Getting more detail

```python
import logging

logging.getLogger("saeflow").setLevel(logging.DEBUG)
```

Or set `SAEFLOW_LOG_LEVEL=DEBUG`. For a suspected fan-out problem, turn on
strict mode — it fingerprints the shared activation buffer around every
delivery and names the consumer that wrote to it:

```python
import saeflow as sf

sf.set_strict(True)
```
