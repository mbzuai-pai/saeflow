# Sweeps and autotuning

Two different searches, often confused: a **sweep** explores hyper-parameters and changes
what is learned; **autotuning** explores execution knobs and cannot.

## Sweeps

A sweep file is a normal run config plus a `sweep:` section:

```yaml
name: pythia-k-sweep
backbone: {type: causal_lm, model: EleutherAI/pythia-70m, layers: [3]}
data: {type: text, batch_size: 16, kwargs: {dataset: NeelNanda/pile-10k, tokenizer: EleutherAI/pythia-70m}}
runtime: {mode: async, max_steps: 20000}
saes:
  - {name: topk, hook: resid_post_3, sae: {class: TopKSAE, expansion_factor: 16, k: 64}, lr: 3.0e-4}
logging: {wandb: true, wandb_project: saeflow, wandb_group: pythia-k-sweep}

sweep:
  grid:
    saes.0.sae.k: [16, 32, 64, 128]
    saes.0.lr: [1.0e-4, 3.0e-4]
  name_template: "{base}-k{index:03d}"
```

```bash
saeflow sweep configs/sweep_k.yaml --dry-run   # list the members
saeflow sweep configs/sweep_k.yaml             # run them in sequence
saeflow sweep configs/sweep_k.yaml --index 3   # run one member
```

Each member is an ordinary `RunConfig` — there is no separate sweep code path — and each
records the overrides that produced it in its notes, so a result traces back to its point
in the search space.

For a cluster, one array task per member:

```bash
#SBATCH --array=0-7
saeflow sweep configs/sweep_k.yaml --index $SLURM_ARRAY_TASK_ID
```

`strategy: random` with `num_samples` samples the grid deterministically from `seed`, and
`trials:` takes an explicit list of override sets for hand-picked combinations.

## Autotuning

Autotuning maximises **effective trained activation vectors per second** by searching
execution knobs only:

```yaml
tune:
  enabled: true
  strategy: coordinate      # or "grid"
  warmup_steps: 3
  measure_steps: 20
  search:
    data.batch_size: [8, 16, 32, 64]
    runtime.mode: [sync, async]
    runtime.queue_depth: [1, 2, 4]
```

```bash
saeflow autotune configs/pythia_topk.yaml --write configs/tuned.yaml
```

Coordinate descent tunes one knob at a time, keeping the best value found so far:
`sum(len(v))` trials instead of `prod(len(v))`.

### Why this cannot change your results

The searchable keys are an allowlist (`AutoTuner.SAFE_KEYS`), and asking for anything
else raises. Each one is inert by construction:

- **`data.batch_size`** — the activation buffer re-chunks rows independently of producer
  batching, so the autoencoder sees the same rows in the same microbatches. When the
  batch size changes, `runtime.max_steps` is rescaled so the sample budget is preserved.
- **`runtime.mode`** and **`runtime.queue_depth`** — the asynchronous runtime hands the
  router the identical batch sequence; only the overlap changes.
- **`runtime.copy_mode`** — cloning versus sharing a read-only tensor.

Tuning runs before training, on throwaway trainers, so it cannot perturb model state
either. `tests/integration/test_invariants.py` asserts the resulting weights bitwise.

## Reading a sweep

`explained_variance` against `l0` is the frontier. Group runs in W&B with
`logging.wandb_group` and compare at matched `l0`: a dictionary that reconstructs better
at the same sparsity is genuinely better, while one that reconstructs better at higher
`l0` may just be less sparse.

Also watch `features/dead_fraction`. A dictionary with 40% dead features is effectively
smaller than configured, and the fix is usually the auxiliary loss (top-k) or
`resample_dead_every` (ReLU), not a bigger dictionary.
