# Benchmarks

```bash
python -m benchmarks.run --suite smoke                 # quick, CPU
python -m benchmarks.run --suite full --device cuda --output benchmarks/results/a100.json
```

## What is measured

| Metric | Meaning |
| --- | --- |
| `rows_per_second` | activation vectors produced per second |
| `trained_rows_per_second` | vectors that reached an optimizer step, summed over consumers |
| routing overhead | throughput with consumers that do no work — the router's own cost |
| `peak_memory_mib` | peak accelerator memory during the measurement |
| multi-consumer scaling | `trained_rows_per_second` relative to a single consumer |

`trained_rows_per_second` is the headline number. It is what the autotuner maximises,
and it is the one that goes up when the library does its job: adding a second
autoencoder should roughly double it, because the backbone pass is shared.

## Measured: one MI210 (ROCm 7.2.2)

Trained rows/s is the sum over autoencoders — the number that goes up when the library
does its job. Produced rows/s is what the backbone manages while sharing the device.

**`full` — d_model 768, 6-layer backbone** (a backbone cheaper than one autoencoder):

| Consumers | Produced | Trained | Scaling |
| ---: | ---: | ---: | ---: |
| 1 | 139,995 | 139,995 | 1.00× |
| 2 | 80,149 | 160,297 | 1.15× |
| 4 | 42,444 | 169,774 | 1.21× |
| 8 | 22,054 | 176,432 | 1.26× |

**`heavy` — d_model 2048, 24-layer backbone** (a backbone shaped like a real model):

| Consumers | Produced | Trained | Scaling |
| ---: | ---: | ---: | ---: |
| 1 | 11,786 | 11,786 | 1.00× |
| 2 | 9,929 | 19,858 | 1.68× |
| 4 | 6,676 | 26,704 | 2.27× |
| 8 | 4,039 | 32,313 | 2.74× |

The gap between the two tables is the whole point. Streaming pays in proportion to how
much of a step the backbone occupies:

- With a **cheap backbone**, one autoencoder already costs more than the forward pass.
  Sharing a pass that was never the bottleneck buys 1.26× at eight consumers.
- With a **realistic backbone**, the forward pass dominates, and the same eight
  consumers reach 2.74× — and production degrades far more gently (2.9× slower for 8×
  the autoencoder work, against 6.3× in the light case).

So the honest rule: **the bigger your backbone relative to your autoencoders, the more
streaming is worth.** For a small model with wide dictionaries, measure before assuming.
For an 8B-parameter backbone, the forward pass is the entire cost and sharing it is the
only sensible design.

## Measured against another implementation

Throughput claims about a library are only meaningful next to something. This is
SAEFlow and `sae-diffusion` -- an independently written TopK-with-AuxK trainer
for diffusion transformers -- driving **the same loaded SANA-Sprint instance in
the same process**, on one RTX PRO 6000 at 1024x1024, four prompts per call, TopK
autoencoders at expansion 16 and k 64. Neither side runs evaluators, checkpoints,
or a fitted-centre transform; warm-up is untimed; and every rate is normalised by
the producer calls and optimizer steps each library *actually* performed rather
than by what the loop asked for.

| Autoencoders | SAEFlow img/s | Other img/s | Ratio | SAEFlow peak | Other peak |
| --- | --- | --- | --- | --- | --- |
| 1 | 33.11 | 31.40 | 1.05x | 9.94 GiB | 9.26 GiB |
| 3 | 21.94 | 20.18 | 1.09x | 11.75 GiB | 11.86 GiB |
| 7 | 13.05 | 12.14 | 1.07x | 15.39 GiB | 18.90 GiB |

**Throughput is close to a tie** -- five to nine per cent, consistently in
SAEFlow's favour but not the difference that decides anything. Both are limited
by the same generation.

**Memory is where they separate, and only as the fan-out widens.** At one
autoencoder SAEFlow costs slightly more; at seven it costs 3.5 GiB less, and the
gap grows with each one added.

The reason is buffering, and it checks out arithmetically. The other
implementation keeps a fixed 131,072-token buffer *per hook*: at 1152 dimensions
in bfloat16 that is 0.28 GiB each, 1.97 GiB across seven -- and its refill
concatenates a fresh block before releasing the old one, so the transient peak is
twice that, 3.94 GiB. SAEFlow sizes each consumer's buffer from that consumer's
own batch size, 0.49 GiB across the same seven. The difference at the peak is
3.45 GiB predicted against 3.51 GiB measured.

Peak memory is what caps how many dictionaries fit on one card, so this is the
number that changes what you can run -- and unlike the throughput difference, it
is structural rather than incidental.

### The cost of a consumer, measured

Both series fit `time_per_image = backbone + n x autoencoder` almost exactly --
the three-autoencoder point is predicted to 21.9 img/s against 21.94 measured:

| | Backbone | Each autoencoder |
| --- | --- | --- |
| SAEFlow | 22.5 ms/image | 7.7 ms/image |
| Other | 23.4 ms/image | 8.4 ms/image |

So on this workload autoencoder compute overtakes the backbone at **three**
dictionaries, and the "adding consumers is nearly free" intuition holds only
below that. Past it, either shard the autoencoders across ranks -- which runs the
backbone once and broadcasts, see [Distributed training](distributed.md) -- or
make them narrower. The crossover moves with the backbone: a bigger model or a
higher resolution pushes it up, and a cheap backbone pushes it to one.

`scripts/compare_sae_diffusion.py` covers the other half of the comparison,
which is whether the two compute the same thing at all; see
[Reproducing another implementation's numbers](migration.md#reproducing-another-implementations-numbers).

## Interpreting the scaling curve

Adding consumers costs nothing until autoencoder compute overtakes the backbone. The
`fanout` rows show where that happens for your model; past that point, either shard the
autoencoders across ranks or shrink them.

If `routing_overhead` is a meaningful fraction of `fanout`, the backbone is too small for
streaming to pay off — for a very cheap backbone, caching activations may genuinely win.

## Measuring honestly

Two mistakes cost this suite two rounds of wrong numbers, and both inflate the
headline scaling ratio rather than deflating it:

**Do not allocate inside the timed region.** The suite originally built its ~200 MB
input tensor inside the timed callable. Every configuration paid the same fixed cost,
which hurts the *fastest* configuration proportionally most — and the fastest
configuration is the single-consumer baseline every ratio is divided by. Hoisting it out
raised the CPU baseline from 50.4k to 69.3k rows/s and cut the reported 2-consumer
scaling from 1.33× to 1.18×.

**Run long enough to reach steady clocks.** Accelerator clocks ramp under sustained
load. A two-second measurement reports the ramp, not the throughput, and it does so
unevenly: the cheapest configuration finishes before the clocks arrive. The symptom is
unmistakable once you look for it — *production* throughput appearing to **increase**
when you add a consumer, which is impossible, since the backbone does identical work
either way. If you see that in your own numbers, the measurement is too short.

The `full` suite runs 500 steps per configuration with a 30-step per-configuration
warm-up and a suite-level warm-up pass before the first measurement.

## Memory over a long run

```bash
python scripts/soak.py --minutes 240 --mode async --consumers 4 --checkpoint-every 5000
```

The soak harness runs for a wall-clock duration and checks what short tests cannot: that
live tensor storage stays flat, that the delivery ledger stays clean across epoch
wrap-arounds, that repeated checkpoint round-trips do not accumulate, and that the loss
stays finite.

It reports two memory numbers, and the distinction matters:

| Metric | What it means |
| --- | --- |
| **live tensor storage** | Bytes held by reachable tensors. Flat ⇒ the library retains nothing. **This is the pass criterion.** |
| **process RSS** | Informational. Also reflects allocator behaviour. |

On CPU with the asynchronous runtime, RSS climbs for a while even when nothing leaks:
the backbone allocates activations on the producer thread and the trainer frees them on
the consumer thread, and cross-thread frees are not returned to the OS promptly. A
representative three-minute run holds tensor storage at 185 MiB (+1.7 MiB/h) while RSS
goes 894 → 1377 MiB.

If that matters for your deployment:

- on an accelerator this does not arise — activations live in the CUDA/HIP caching
  allocator, which reuses blocks by design;
- on CPU, `runtime.mode: sync` removes the producer thread entirely;
- on glibc, `MALLOC_ARENA_MAX=2` bounds per-thread arena growth.

## Regression tracking

The nightly workflow runs the suite and uploads results as an artifact. Compare across
releases with matched `--suite` and hardware; the numbers are not comparable across
different machines.
