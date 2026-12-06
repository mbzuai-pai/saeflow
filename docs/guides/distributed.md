# Distributed training

Two independent parallel dimensions, chosen per run.

## Replicated

Every rank runs a backbone replica over its own data shard and hosts a replica of every
autoencoder. Gradients are averaged before the update.

```text
rank 0: backbone ─► SAE A, SAE B, SAE C  ┐
rank 1: backbone ─► SAE A, SAE B, SAE C  ├─ gradients averaged
rank 2: backbone ─► SAE A, SAE B, SAE C  ┘
```

Activation production scales linearly with the world size. A `W`-rank run is
semantically identical to a single-rank run at `W ×` the batch size — the equivalence
`tests/distributed/test_equivalence.py` asserts.

Use it when the backbone is the bottleneck, which is the usual case.

!!! warning "Three exceptions, and one is a default"

    Gradient averaging reproduces the larger batch only for computations that
    treat rows independently. Three things break that, and SAEFlow warns about
    each rather than quietly producing numbers that do not mean what the config
    says:

    | What | Why | Measured divergence, 1 rank vs 2 |
    | --- | --- | --- |
    | `BatchTopKSAE` | selects the top `k × n_rows` *across the batch*, which under replication is one rank's shard | changes the forward pass outright |
    | `AuxiliaryTopKLoss(normalize=True)` | divides the auxiliary error by the batch's total error | 1.6e-01 |
    | `ReconstructionLoss("normalized_mse")` | divides by the batch's variance about its mean | 2.0e-01 |

    The second is the **default objective for `TopKSAE`**, so the most ordinary
    multi-GPU configuration in the library hits it. It stays dormant while no
    feature is dead and becomes live once resampling has something to do.

    A row-separable setup — any per-row architecture, `reconstruction` with
    `sum_mse`, and `auxk` with `normalize: false` — is equivalent to a single
    rank at `W ×` the batch size, and `tests/distributed/test_equivalence.py`
    asserts exactly that. Otherwise, read the numbers as a `W`-rank result and
    compare them only against other `W`-rank runs.

    Custom components declare themselves the same way, via
    `SAE.selection_is_batch_global` and `Loss.is_batch_global`.

## Sharded

One rank runs the backbone and broadcasts activations; the autoencoders are partitioned
across the remaining ranks, each owning its trainers outright.

```text
rank 0: backbone ─┬─► rank 1: SAE A, SAE D
                  ├─► rank 2: SAE B, SAE E
                  └─► rank 3: SAE C, SAE F
```

No gradient synchronisation is needed, and each autoencoder sees the same stream at the
same batch size as a single-process run — so results match **bitwise**.

Use it when autoencoder compute or memory dominates: many wide dictionaries against one
modest backbone.

## Choosing

```python
import saeflow as sf

ctx = sf.DistributedContext.single_process()
plan = sf.plan_placement(["topk64", "topk32"], context=ctx, mode="auto")
print(plan.describe())
```

`"auto"` picks sharded only when there are enough autoencoders to keep the non-producing
ranks busy (at least two per consumer rank); otherwise it replicates, because scaling
activation production usually wins.

## Launching

```bash
torchrun --nproc_per_node=8 -m saeflow.cli.main train configs/pythia_topk.yaml
torchrun --nproc_per_node=8 -m saeflow.cli.main train configs/many_saes.yaml --parallel-mode sharded
```

Multi-node uses the standard `torchrun` rendezvous flags.

To verify a real multi-GPU setup end to end, `scripts/validate_multigpu.py` drives a
synthetic backbone -- no model download -- and checks the things that only real hardware
can prove: that every rank routed the expected number of steps, that the delivery ledger
is clean on each of them, and that replicas agree after gradient averaging.

```bash
torchrun --standalone --nproc_per_node=8 scripts/validate_multigpu.py \
    --mode replicated --steps 300 --consumers 4
torchrun --standalone --nproc_per_node=8 scripts/validate_multigpu.py \
    --mode sharded --steps 300 --consumers 14
```

Add `--minutes` and `--checkpoint-every` to turn the same script into a soak.

## What each rank does

`DistributedContext.from_env()` reads `RANK`, `WORLD_SIZE`, and `LOCAL_RANK`, picks
`nccl` on accelerators and `gloo` on CPU, and becomes a no-op object when the environment
does not describe a distributed job — so the same code path serves single-process runs.

Only four collectives are used anywhere in the library:

| Collective | Where | Why |
| --- | --- | --- |
| `broadcast` | `SAETrainer.__init__` | every rank starts from identical weights |
| `all_reduce` (mean) | `train_step` | gradient averaging |
| `all_reduce` (sum/max) | `global_stats()` | consistent dead-feature detection |
| `barrier` | checkpointing, shutdown | ordering |

!!! warning "Collectives must be reached by every rank"
    `SAETrainer.global_stats()` and `FeatureStatistics.reduced()` are collective. Calling
    them under `if rank == 0:` deadlocks every other rank. Compute first, then guard the
    part that writes.

## Checkpoints across ranks

`shared.pt` holds what every rank agrees on: the run config and metadata. Each rank
writes its own `rank{N}.pt` with the stream position, buffer contents, RNG state,
delivery ledger, and the autoencoders it is responsible for persisting.

Responsibility falls to the lowest-numbered rank that owns each autoencoder. In
replicated mode every rank holds an identical copy, so that is always rank 0 and the
checkpoint carries exactly one copy of each. In sharded mode the owners are disjoint, so
each rank writes its own — which is the only way a sharded checkpoint ends up containing
every autoencoder, since rank 0 there runs the backbone and owns none of them.

Resuming with a different world size is refused rather than silently changing the data
stream. Start a fresh run, or resume with the original size.
