# Command line

Five subcommands. Every one of them takes a run configuration as its only
positional argument and `--set KEY=VALUE` to override any field in it, so the
same file serves a smoke test and a production run.

This page lists the whole surface, and a test fails if the parser and this page
disagree.

```bash
saeflow --help
saeflow --version
saeflow -v train configs/smoke.yaml   # -v enables debug logging
```

## `saeflow train`

Run one configuration to completion.

| Option | Meaning |
| --- | --- |
| `--set KEY=VALUE` | Override a config value, e.g. `--set saes.0.lr=1e-4`. Repeatable. |
| `--max-steps N` | Cap on producer steps. Overrides the config, for a quick truncated run. |
| `--resume WHAT` | `auto`, `never`, or an explicit checkpoint directory. |
| `--parallel-mode MODE` | `auto`, `replicated`, or `sharded`. See [Distributed training](../guides/distributed.md). |

`--resume auto` picks up the newest checkpoint in the run's output directory and
is safe to leave on permanently: with nothing to resume from, it starts fresh.
That makes it the right default for a requeueing scheduler, where the same
command may be the first attempt or the fifth. See
[Checkpoints and resume](../guides/checkpoints.md).

```bash
saeflow train configs/pythia_topk.yaml --resume auto
```

## `saeflow sweep`

Expand a sweep specification and run its members.

| Option | Meaning |
| --- | --- |
| `--set KEY=VALUE` | As above, applied to every member. |
| `--index N` | Run only member `N`. This is the array-job hook. |
| `--dry-run` | Print the members and exit without running anything. |
| `--max-steps N` | Cap on producer steps, applied to every member. |

```bash
saeflow sweep configs/sweep_k.yaml --dry-run
saeflow sweep configs/sweep_k.yaml --index $SLURM_ARRAY_TASK_ID
```

## `saeflow autotune`

Search execution knobs — queue depth, batch size, copy mode — for throughput,
without touching anything that changes what is learned. See
[Sweeps and autotuning](../guides/sweeps.md).

| Option | Meaning |
| --- | --- |
| `--set KEY=VALUE` | As above. |
| `--write PATH` | Write the tuned configuration here instead of only reporting it. |

## `saeflow eval`

Evaluate autoencoders that are already trained. Loads a checkpoint, streams
fresh activations through it, and reports the configured metrics — the same
evaluators the training loop runs, against data the run never saw.

| Option | Meaning |
| --- | --- |
| `--set KEY=VALUE` | As above. |
| `--checkpoint DIR` | Checkpoint directory. Defaults to the latest in the run's output directory. |
| `--steps N` | Producer steps of evaluation data. |

```bash
saeflow eval configs/pythia_topk.yaml --steps 200
```

## `saeflow info`

Print environment and version information: package version, torch build,
accelerator, and the distributed backend that would be selected. Takes no
options. Paste its output into a bug report.

## Shipped configurations

Seven configurations ship with the package, under `configs/`. They are meant to
be copied and edited.

| File | What it is |
| --- | --- |
| `configs/smoke.yaml` | Smallest thing that exercises the whole loop. Runs on CPU in under a minute; use it to check an install. |
| `configs/pythia_topk.yaml` | The reference run: TopK autoencoders on a Pythia residual stream. |
| `configs/bert_encoder.yaml` | An encoder-only backbone, showing `encoder_layer_*` hooks and `token_type_ids`. |
| `configs/dit.yaml` | A diffusion transformer, with timestep sampling. |
| `configs/many_saes.yaml` | Seven autoencoders on one backbone pass — the fan-out case, and what the sharded mode is for. |
| `configs/sana_sprint.yaml` | SAEs on a diffusion transformer's residual stream, captured from generation. See [Models](../guides/models.md#diffusion-pipelines-in-detail). |
| `configs/sweep_k.yaml` | A sweep specification. Pass this to `saeflow sweep`, not `saeflow train`. |
