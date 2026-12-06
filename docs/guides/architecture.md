# Architecture

One expensive forward pass, many cheap consumers. Everything else in SAEFlow
follows from that shape, so it is worth seeing before reading any API.

## The whole system

```mermaid
flowchart TB
  DS["DataSource<br/><small>tokens · latents · tensors</small>"]
  BB["Backbone<br/><small>frozen model + forward hooks</small>"]
  AP["ActivationProducer<br/><small>one forward, stamps a uid</small>"]
  RT["ActivationRuntime<br/><small>sync, or async via a queue</small>"]
  RR{{"ActivationRouter"}}
  DL[("DeliveryLedger<br/><small>proves exactly-once</small>")]

  DS --> BB --> AP --> RT --> RR
  RR -.records every delivery.-> DL

  RR --> C1["SAETrainer<br/>topk64"]
  RR --> C2["SAETrainer<br/>topk32"]
  RR --> C3["SAETrainer<br/>relu"]
  RR --> C4["ActivationRecorder<br/>FeatureExampleRecorder<br/><small>any ActivationConsumer</small>"]

  classDef box fill:#eef2ff,stroke:#4f46e5,color:#1e1b4b
  classDef hub fill:#ddd6fe,stroke:#4f46e5,color:#1e1b4b
  classDef store fill:#fff7ed,stroke:#c2410c,color:#431407
  classDef sink fill:#ecfdf5,stroke:#047857,color:#022c22
  class DS,BB,AP,RT box
  class RR hub
  class DL store
  class C1,C2,C3,C4 sink
```

The backbone runs **once** and the activations fan out. Adding a fourth
autoencoder costs one more consumer, not one more forward pass — that is the
entire economic argument for the library, and
[Benchmarks](benchmarks.md) measures how well it holds.

Two properties are load-bearing here. The router never learns what an
autoencoder is — it understands only the `ActivationConsumer` protocol, which is
why a recorder or a probe drops in beside a trainer. And the `DeliveryLedger`
tracks a per-`(consumer, hook)` uid sequence, so "every consumer saw every
batch exactly once" is *verified at the end of the run* rather than assumed.

## Inside one trainer

```mermaid
flowchart TB
  IN["ActivationBatch"] --> TF["Transform"] --> BUF["ActivationBuffer"]
  BUF --> MB["microbatch"] --> SAE["SAE.forward"] --> LOSS["Loss"] --> BW["backward<br/>average · clip · step"]
  SAE -.features.-> ST[("FeatureStatistics")]
  ST -.dead mask.-> LOSS
  BW -.on a schedule.-> EV["EvaluationSuite"]

  classDef box fill:#eef2ff,stroke:#4f46e5,color:#1e1b4b
  classDef store fill:#fff7ed,stroke:#c2410c,color:#431407
  class IN,TF,BUF,MB,SAE,LOSS,BW,EV box
  class ST store
```

`Transform` flattens, drops padding, and normalises; `ActivationBuffer`
accumulates rows and releases fixed-size microbatches; `FeatureStatistics`
feeds the dead-feature mask the auxiliary loss needs.

The buffer is the reason throughput knobs are safe to tune. It re-chunks the row
stream independently of how the producer batched it, so the autoencoder sees the
same rows in the same microbatches whatever the backbone batch size was. That is
what lets the autotuner search `data.batch_size` — with the one condition
described in [Sweeps and autotuning](sweeps.md).

Note the two clocks. The producer advances one step per forward pass; the
trainer advances one optimizer step per *microbatch the buffer releases*, and
there are far fewer of those. `every` on an evaluator counts the second kind.

## Sync and async

```mermaid
flowchart LR
  subgraph sync["mode: sync — one thread"]
    direction LR
    S1["produce"] --> S2["route"] --> S3["produce"] --> S4["route"]
  end
  subgraph async["mode: async — producer thread + queue"]
    direction LR
    A1["produce"] --> Q[("ActivationQueue<br/><small>depth = queue_depth</small>")] --> A2["route"]
    A1 -. "overlaps" .- A2
  end
  classDef box fill:#eef2ff,stroke:#4f46e5,color:#1e1b4b
  classDef store fill:#fff7ed,stroke:#c2410c,color:#431407
  class S1,S2,S3,S4,A1,A2 box
  class Q store
```

`async` overlaps the backbone forward with autoencoder training and is what you
want when the backbone dominates. `sync` is deterministic and easier to debug.
Neither changes what is computed: an early stop routes whatever is still queued
rather than discarding it, so the ledger and the data source stay in agreement.

## Two ways to use many GPUs

```mermaid
flowchart TB
  subgraph rep["replicated — scale the backbone"]
    direction TB
    R0["rank 0<br/>backbone → A B C"]
    R1["rank 1<br/>backbone → A B C"]
    R2["rank 2<br/>backbone → A B C"]
    R0 -.gradients averaged.- R1 -.-  R2
  end
  subgraph shd["sharded — scale the autoencoders"]
    direction TB
    S0["rank 0<br/>backbone"]
    SA["rank 1 → A, D"]
    SB["rank 2 → B, E"]
    SC["rank 3 → C, F"]
    S0 -- "activations broadcast" --> SA & SB & SC
  end
  classDef box fill:#eef2ff,stroke:#4f46e5,color:#1e1b4b
  class R0,R1,R2,S0,SA,SB,SC box
```

Pick by what is scarce. **Replicated** multiplies activation production and is
right when the backbone is the bottleneck, which is usual. **Sharded** runs the
backbone once and broadcasts, and is right when autoencoder compute or memory
dominates — many wide dictionaries against one modest model.

Measured on 8×MI210 with pythia-160m: replicated sustained 31.4k rows/s across
three autoencoders; sharded sustained 79.6k rows/s across seven, because the
backbone ran once instead of eight times. See
[Distributed training](distributed.md) for the equivalence each mode promises,
and the three exceptions to it.

## Where the packages live

```mermaid
flowchart TD
  EXP["experiment<br/><small>wires everything, owns the loop</small>"]
  ACT["activation<br/><small>batch · hooks · router · ledger · runtime · transform</small>"]
  BAK["backbone<br/><small>language · dit · generic · zoo</small>"]
  TRN["training<br/><small>trainer · buffer · loss · stats · schedule</small>"]
  SAEP["sae<br/><small>vanilla · topk · batchtopk · jumprelu</small>"]
  EVA["evaluation<br/><small>metrics · downstream · examples</small>"]
  DIS["distributed<br/><small>context · placement · transport</small>"]
  CKP["checkpoint<br/><small>save · rotate · exact resume</small>"]
  CFG["config + cli<br/><small>schema · sweeps</small>"]

  CFG --> EXP
  EXP --> ACT & BAK & TRN & DIS & CKP
  TRN --> SAEP & EVA
  ACT -.protocol.-> TRN

  classDef box fill:#eef2ff,stroke:#4f46e5,color:#1e1b4b
  class EXP,ACT,BAK,TRN,SAEP,EVA,DIS,CKP,CFG box
```

The dependency that is deliberately absent: `activation` does not import
`sae`. The router speaks to the `ActivationConsumer` protocol, so the streaming
machinery has no opinion about what consumes it. Anything that accepts an
`ActivationBatch` can sit in the fan-out — see
[Custom evaluators](custom-evaluator.md) and
[Custom autoencoders](custom-sae.md).

## What is checkpointed

Restarting must be indistinguishable from never stopping, which takes more than
weights:

| Saved | Why it has to be |
| --- | --- |
| SAE weights, optimizer moments | the obvious half |
| Feature statistics, dead-feature mask | dead-feature detection and resampling read them |
| Pending buffer rows | rows accepted but not yet released would otherwise be lost |
| Data source position, shard phase | so ranks resume on their own slice, not each other's |
| Delivery ledger | so exactly-once is verifiable *across* a resume |
| Every RNG stream | shuffling and resampling must continue, not restart |

Autoencoder state lives in the rank files, written by the lowest-numbered rank
that owns each one — which is what makes a sharded checkpoint contain every
autoencoder rather than none. [Checkpoints and resume](checkpoints.md) has the
layout.
