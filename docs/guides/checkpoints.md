# Checkpoints and resume

## What is saved

A resumed run must be indistinguishable from an uninterrupted one, which takes more than
model weights:

| Component | Why it matters |
| --- | --- |
| SAE parameters | the obvious part |
| Optimizer moments | Adam without its moments restarts with a different effective step size |
| Transform buffers | running normalisation statistics |
| Feature statistics | dead-feature detection depends on the full history |
| Cached dead mask | refreshed only every `dead_check_every` steps, so it cannot be recomputed mid-window |
| Activation buffer rows | rows already read from the stream but not yet trained on |
| Data source position | the next sample, not the next epoch |
| Producer uid counter | keeps delivery accounting exact across the restart |
| RNG state | Python, NumPy, and Torch, per rank |

`tests/integration/test_resume.py` asserts that 12 + 12 steps produce bitwise the same
weights as 24 steps.

## Layout

```text
runs/my-run/checkpoints/
  step_000002000/
    meta.json     versions, metrics, trainer names
    shared.pt     config and run metadata — kilobytes
    rank0.pt      autoencoders, optimizer, statistics, stream position,
                  buffers, delivery ledger, RNG — most of the size
    rank1.pt
  latest -> step_000002000
  best.json
```

Autoencoder state lives in the rank files, written by the lowest-numbered rank that
owns each one. In replicated placement every rank holds an identical copy, so that is
always rank 0 and the checkpoint carries exactly one copy of each; in sharded placement
the owners are disjoint and every rank writes its own.

It has to work that way. Putting the autoencoders in `shared.pt` — which only rank 0
writes — is correct for replicated runs and silently wrong for sharded ones, where rank 0
runs the backbone and owns no autoencoders at all. That was a real defect: the run logged
a successful checkpoint containing nothing, and the resume started from random weights.

## Configuring

```yaml
checkpoint:
  every: 2000          # producer steps between saves; 0 disables periodic saves
  keep_last: 3
  keep_best: true
  monitor: loss
  mode: min
  resume: auto         # "auto" | "never" | an explicit directory
  save_at_end: true
```

`resume: auto` picks up the latest checkpoint in the run directory if one exists, which
makes a preempted Slurm job resumable by simply resubmitting it.

## Step budgets across a resume

`runtime.max_steps` is the **total** for the run, not per invocation. A job interrupted
at step 12 of 24 executes the remaining 12 when it resumes.

## Preemption

`SIGTERM` and `SIGINT` are caught: the current step finishes, a checkpoint is written,
and `RunSummary.interrupted` is set. On Slurm, ask for advance warning:

```bash
#SBATCH --signal=B:TERM@120
```

## Loading an autoencoder afterwards

<!-- skip: reads a checkpoint left by a completed run -->
```python
payload = sf.CheckpointManager("runs/my-run/checkpoints").load()
state = payload.trainers["topk64"]
sae = sf.SAE.from_config(state["sae_config"])
sae.load_state_dict(state["sae"])
```

Or export a single autoencoder as a self-contained file:

```python
import saeflow as sf

trainer = sf.SAETrainer("topk64", "resid", sf.TopKSAE(64, 256, k=8))
trainer.sae.save_pretrained("artifacts/topk64.pt")
sae = sf.SAE.load_pretrained("artifacts/topk64.pt")
```

## Compatibility

Checkpoints carry a `format_version` and configs a `schema_version`. Reading a file
written by a newer SAEFlow fails with a clear message rather than misinterpreting it;
older files stay readable within a major version.
