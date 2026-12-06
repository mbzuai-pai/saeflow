# Changelog

All notable changes to SAEFlow are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **The test suite could not be collected from a `[dev]` install.** `griffe` lived
  only in the `docs` extra while `tests/unit/test_docs_tooling.py` imports it at
  module scope, so all three Python versions failed at collection on the first CI
  run ever performed -- while the local suite was green, because a development
  machine has every extra installed.

  A test now checks statically that every module-level import in `tests/`,
  `tools/`, `benchmarks/`, and `scripts/` is something `pip install -e ".[dev]"`
  actually provides. It reproduces the failure exactly when `griffe` is removed
  from the extra, and it needs none of the packages it reasons about.

  This is the class of bug a local gate cannot catch by construction, which is
  the argument for CI existing; it found this on its first run.

## [0.4.1] - 2026-08-24

0.4.0 showed SAEFlow *could* train what `sae-diffusion` trains. This shows it
computes the same thing, and what it costs relative to that implementation.

### Numerical equivalence

Given the same activations, the same initial weights, and matched
hyper-parameters, the two agree to **2.1e-07** -- float32 accumulation noise --
with the first step identical to sixteen digits. Verified on 32,768 real
SANA-Sprint activations as well as on synthetic ones, and with the auxiliary term
carrying 3,818 genuinely dead features, where the final explained variance is
identical to ten digits.

Getting there needed four settings matched and two unit conversions, all now
written down in
[Reproducing another implementation's numbers](docs/guides/migration.md). The one
that cost time: SAEFlow clips gradients at 1.0 by default and the reference does
not clip at all, which left the *first* step matching exactly and every step
after it drifting -- the signature of a difference in the update rather than the
forward pass.

`scripts/compare_sae_diffusion.py` runs the comparison; five regression tests
pin it, skipped unless `SAEFLOW_SAE_DIFFUSION_SRC` names a checkout.

### Added

- **`project_decoder_grad`** on every autoencoder. Removing the decoder
  gradient's parallel component (Bricken et al.) and renormalising the decoder
  after the step were one switch, and they are two decisions: several published
  implementations renormalise without projecting, and reproducing one was
  impossible while the two were welded together.

### Documentation

- **Choosing `k`, expansion factor, learning rate, and run length** -- measured
  rather than asserted, on 200,000 real activation rows. The finding worth having:
  explained variance **peaks at 8x expansion and then stops**, with 16x and 32x
  within 0.0002 of each other while dead features climb from 22% to 55%. Also
  that the best reconstruction and the best feature use sit at different learning
  rates. This was the largest remaining gap for a new user.

- **An efficiency comparison** against the same implementation, both driving one
  loaded SANA-Sprint in one process. Throughput is a near-tie -- 5 to 9 per cent,
  in SAEFlow's favour, at one, three, and seven autoencoders. Memory is not: at
  seven dictionaries SAEFlow peaks 3.5 GiB lower, because the other keeps a fixed
  token buffer per hook and doubles it while refilling. Both series fit
  `backbone + n x autoencoder` closely enough to name the crossover: on this
  workload autoencoder compute overtakes generation at **three** dictionaries.

- **`loss_recovered` on real text**, which it had never been run on -- only on
  random tokens, where the denominator is near zero and the guard returns NaN.
  The four raw numbers are now tabulated for both ablation baselines, including a
  legitimately negative score, which is what an undertrained dictionary looks
  like rather than a bug.

## [0.4.0] - 2026-08-24

SAEFlow assumed one batch, one forward, one activation per hook. A diffusion
pipeline breaks that: it runs a sampling loop, and the interesting activations
come from inside a procedure that calls one module repeatedly. This release
removes the assumption, which turns out to be the general fix -- beam search and
agent rollouts are the same shape.

Verified against real models: SANA-Sprint and PixArt-Sigma on an RTX PRO 6000,
and seventeen `transformers` models across four families.

The end-to-end check, three autoencoders on SANA-Sprint activations captured from
generation at 1024x1024 -- 2500 producer steps, 30.7M activation rows at 62.7k
rows/s on one GPU:

| Block | Explained variance | L0 | Dead |
| --- | --- | --- | --- |
| 0 | 0.984 | 64 | 0% |
| 13 | 0.810 | 64 | 0% |
| 27 | 0.636 | 64 | 0% |

Deeper blocks reconstruct less well at the same width and sparsity, which is the
expected shape; the point here is that all three trained.

### Added

- **`PipelineBackbone` captures from a procedure.** `pipeline` is whatever gets
  called; `module` names the `nn.Module` inside it that carries the taps and that
  device, dtype, and freezing apply to. The root need not be an `nn.Module`, which
  is what blocked wrapping a `diffusers` pipeline before -- `GenericBackbone`
  raised `AttributeError: 'Pipeline' object has no attribute 'eval'`.

  `backbone_for` dispatches to it automatically, resolving `layers=[0, -1]`
  against the denoiser's own block stack. `build_backbone` gained
  `type: pipeline`, so `saeflow train` drives one from YAML.

- **`HookPoint(reduce=...)`, and multi-fire is no longer silent.** A module that
  fires more than once in one capture used to keep the last activation and discard
  the rest without a word: at four denoising steps, three quarters of the
  activations the backbone had just paid to compute. `reduce="concat"` keeps every
  firing, `"last"` keeps the final one, and **omitting it now raises** -- with a
  message naming both options, because a sampling loop is exactly what this looks
  like.

- **`HookPoint(site="delta")`** captures a block's output minus its input: the
  update the block contributes rather than the stream it sits on. The subtraction
  is promoted to float32 because in bfloat16 the difference of two nearby
  activations is mostly cancellation, and the update is the quantity being
  cancelled. Measured on SANA-Sprint block 0: stream norm 2900.9, update 2627.4.

- **`VisionEncoderBackbone` and `AudioEncoderBackbone`.** `vit` and `clip` already
  dispatched to the *text* adapter, which forwards `input_ids` -- so every vision
  model the zoo claimed to handle failed at its first forward. Vision towers take
  `pixel_values` and audio front-ends take `input_values`, and they now have
  adapters that know it.

- **`PromptSource`** streams raw prompt strings from JSONL, JSON, or text, with
  `split_prompts` for deterministic train/validation/evaluation partitions. It
  deliberately does not tokenise: a generative pipeline does that itself.

- **`mean_center`**, a centre fitted once and then frozen, optionally the
  **geometric median**. `RunningStandardize(center=True, scale=False)` already
  subtracts a running mean and cannot subtract a robust one. On a cloud with one
  per cent of outliers at +300, the geometric median recovers the true centre to
  0.01 where the mean is dragged by 3.0. Fitted over an exact row count rather
  than to a batch boundary, so the estimate does not depend on batch grouping.

- **`TESTED_MODELS`**, nineteen models loaded, tapped, and driven, with the width
  and hook name that came back. `scripts/verify_zoo.py` re-checks them against the
  running library, so a `transformers` release that renames a layer stack shows up
  as a mismatch rather than as a bug report. Rendered in the new
  [Models](docs/guides/models.md) guide, with a test that the two cannot diverge.

- **The dispatch table went from 19 `model_type` values to 60**, adding Qwen3,
  Gemma 2/3, OLMo 2, Granite, StarCoder2, ModernBERT, Mixtral, the
  encoder-decoders, and the vision and audio families -- plus five dual-tower
  models it now refuses by name instead of guessing.

### Fixed

- **Encoder-decoders were dispatched as causal.** T5 and BART declare
  `ForConditionalGeneration`, which sent them to `AutoModelForCausalLM`, which
  refuses to load either. `config.is_encoder_decoder` is now checked before the
  architecture suffix, and the encoder is called directly -- both the correct
  activation and the cheaper pass, since the decoder is wasted work when nothing
  taps it.

- **Dual-tower models are refused rather than guessed.** CLIP, SigLIP, and Whisper
  have two stacks and no right default; the error names both adapters to construct
  instead of picking one and being wrong half the time.

- **A loss with no differentiable term now says so.** Naming `auxk` on its own --
  it is a correction to a reconstruction loss, not a loss -- produced
  `RuntimeError: element 0 of tensors does not require grad`, which points at
  autograd rather than at the configuration. This one cost an hour of the release
  it is being fixed in.

### Changed

- A hook that fires more than once without a `reduce` policy raises instead of
  silently keeping the last activation. Existing single-forward backbones fire
  once and are unaffected.

## [0.3.1] - 2026-08-24

An audit of what the code does against what the documentation says it does.
Everything below was found by comparing the two mechanically rather than by
reading, and the checks that found each one are now tests.

### Fixed

- **The API reference published wrong types and wrong defaults for 19 groups of
  parameters.** `VanillaSAE` was documented as taking `dtype` and `device` as
  *required* `int` arguments; they are optional `DTypeLike | None` and
  `DeviceLike | None`. `RunConfig` typed all seven of its sections as
  `BackboneConfig`. Every autoencoder, both language-model adapters, all three
  runtimes, `LoggingConfig` and the evaluators were affected.

  The docstrings were correct. numpydoc lets one entry name several parameters
  --- `tied_init, normalize_decoder, apply_b_dec_to_input, dtype, device` --- and
  griffe expands such a group by copying the *first* name's annotation and
  default onto every name in it. The grouping reads well in `help()` and is
  legitimate numpydoc, so it stays in the source and is expanded at build time,
  in the extension that already rewrites Sphinx roles for the same reason.
  874 rendered parameter rows were then checked against `inspect.signature`.

- **`CausalLMBackbone` and `BidirectionalLMBackbone` documented none of their
  nine constructor parameters.** Neither defines `__init__`, so the page showed
  a nine-keyword signature with no explanation of any of it --- on the adapters
  most readers reach first. They now describe what each family changes and
  point at the base class for the rest.

- **`d_model` on the three activation runtimes, and `warn_unsubscribed` on
  `ActivationRouter`,** were undocumented.

- **The README still apologised for 0.1.0 not being published.**

### Documentation

- **A command line reference.** `saeflow eval` shipped and appeared on no page
  at all; `--resume` was undocumented while an entire guide is devoted to
  resuming. The page covers all five subcommands, every flag, and the six
  shipped configurations --- three of which nothing referenced.

- **The four `examples/` scripts are listed** in Getting started. Nothing had
  pointed at any of them, which makes them unreachable for anyone reading the
  built site rather than the repository.

- **An architecture page**, five diagrams: the fan-out from one backbone pass to
  many consumers, what happens inside a trainer, where the queue sits in async
  mode, the two placement modes with their measured throughputs, and the package
  map -- including the dependency that is deliberately absent, since
  `activation` never imports `sae`.

- **mermaid is vendored.** mkdocs-material fetches it from unpkg at runtime, so
  a doc site read locally without internet loses every diagram. It now ships in
  `docs/assets/js/` (docs only; the wheel is unaffected) and the blocks carry
  the class `mermaid-diagram` rather than `mermaid`, because material's own
  loader claims the latter and would render each block a second time -- parsing
  the SVG the first pass produced and replacing the diagram with a syntax-error
  graphic.

- **The multi-GPU row named one exception where there are three.** The code and
  the changelog had been corrected; the README and index tables had not, which
  is the same gap the documentation review was commissioned to find.

### Testing

- Four new checks, each verified to fail when the drift it guards against is
  reintroduced: the command line reference against the real argparse parser;
  every shipped config and example against the prose; no grouped parameter
  entry surviving the build-time expansion; and that expansion preserving
  names, sections, and idempotence across all 1778 docstrings.

## [0.3.0] - 2026-08-24

### Added

- **`backbone_for` picks the adapter for you.** SAEFlow could already tap a
  causal LM, an encoder, a diffusion transformer, and any `nn.Module` -- but it
  could not answer the first question a new user has, which is *which of those
  is my model?* That meant reading a guide before running anything.

  `backbone_for` decides from the model: from the Hub config for a name, from
  `model.config` and the layer stack for a module. `GPTNeoXForCausalLM` gets the
  causal adapter and `resid_post_*` hook names, `BertForMaskedLM` gets the
  bidirectional one and `encoder_layer_*`, and a `ViTForImageClassification` is
  an encoder stack like any other. What comes back is the same adapter you would
  have built by hand, so nothing is hidden and every keyword still reaches it.

  Verified end to end against real checkpoints: `EleutherAI/pythia-70m` taps
  `resid_post_3/5` at d_model 512, `google-bert/bert-base-uncased` taps
  `encoder_layer_6` at 768.

  Diffusion transformers are deliberately excluded. They need a timestep sampler
  and a noise schedule, which are modelling choices rather than something to
  infer from an architecture name.

- **`describe_model`** reports the decision, the reason for it, and every
  candidate layer stack, fetching the config but never the weights -- cheap
  enough to run against a checkpoint you have not decided to download.

### Fixed

- **Sharded placement deadlocked under the async runtime.** Found by a 24-GPU
  cluster run, not by the suite. The unanimous-stop reduction added for the
  preemption fix ran on the main thread while the activation broadcast ran on
  the producer thread, both on the default process group. Collectives must be
  issued in the same order on every rank, so the two interleaved differently
  across ranks and the job wedged with every GPU pinned at 100% and no output.
  Coordination reductions now use a process group of their own, where they can
  only meet each other.

  Sharded *and* async together had no coverage: the distributed tests were sync,
  and the async tests were single-process. There is now a test for the
  combination, verified to hang without the fix.

- **The producing rank no longer warns that its hooks have no subscribers.** In
  sharded placement it hosts no trainers by design and its subscribers are the
  other ranks, so the warning reported the intended topology as waste.

### Added

- **The diffusion path is verified against a real `diffusers` transformer.**
  Every DiT test until now used a toy module shaped like one, which checks the
  adapter against our own idea of a DiT -- the assumption most worth doubting.
  Against a real `DiTTransformer2DModel`: the block stack is found, the patch
  grid and a per-sample timestep are recorded as provenance, the timestep draw
  is reproducible and leaves the global RNG untouched, and autoencoders train
  end to end with a clean ledger. The nightly workflow installs the extra and
  fails if those tests skip, because `importorskip` otherwise turns a missing
  dependency into a silent pass.

### Fixed

- **Evaluation metrics were wiped between evaluations.** The trainer assigned
  `evaluate()`'s result unconditionally, and that returns one report per
  evaluator that *ran* -- so on every step in between, the metrics vanished, and
  whether a log emission carried `explained_variance` came down to its cadence
  coinciding with the evaluator's. Those are different counters: `log_every`
  advances per producer step, `every` per optimizer step. On a 5,000-step
  cluster run with `log_every: 100` and `every: 500` they never aligned once and
  the metrics file contained no evaluation metrics at all -- while
  [Reading your results](docs/guides/reading-results.md) tells you to watch
  exactly those keys. The most recent results now persist until superseded.

- **`Experiment.close()` never released the process group.** Its docstring said
  "flush loggers and release distributed resources"; it only flushed the logger,
  so every distributed run exited with torch's warning that
  `destroy_process_group()` was never called. Visible at the end of each cluster
  log, and easy to read past.
- **`loss_recovered` reported a confident number when the comparison was
  undefined.** The ratio divides by `loss_ablated - loss_clean`, and the guard
  tested `abs(...)` -- which catches a denominator of zero and lets a *negative*
  one through. Ablation that happens to *improve* the loss then yields a
  sign-inverted ratio: a real run reported `0.22`, reading as "22% recovered",
  when there was no damage to recover. Found by running the evaluator against a
  real language model for the first time. It now reports `NaN` and says why.

### Changed

- **The numerical regression tracks a position-weighted checksum.** A plain sum
  over `W_dec` cancels, so it could not see the dictionary being reordered --
  which is what a change to resampling or to selection order does. Measured
  against four realistic perturbations, the old statistic missed one and the new
  one catches all four, for the cost of a matvec.
- **`TokenizedTextSource` no longer emits a misleading tokenizer warning.**
  Documents are tokenised whole on purpose and then cut into windows, so nothing
  longer than a window reaches the model -- but the tokenizer warned on every
  long document that running it "will result in indexing errors", which cannot
  happen here. Surfaced by a BERT run on the cluster, where it fired constantly.
- **`from_pretrained` is defined once.** The causal and bidirectional versions
  were near-identical twins differing in a single token, the auto-class name,
  which is now a class attribute. Subclasses declare `hf_auto_class` and inherit
  the rest, and `stack=` reaches `from_pretrained` for the first time.

## [0.2.0] - 2026-08-23

### Fixed

An adversarial review of v0.1.0 tested each of the six guarantees in the README
and broke all six. Its sharper finding was about the suite rather than the code:
the tests exercised only the paths on which these defects could not appear. The
exactly-once tests always ran to natural exhaustion; every resume test was
sync + CPU + single-process; the invariant test for runtime modes compared sync
against sync; the one for autotune restated the allowlist it was meant to check.
Those are fixed here alongside the defects they hid. Every finding below is
covered by a test in `tests/regression/test_adversarial_review.py` or
`tests/distributed/test_checkpoint_roundtrip.py`.

- **Sharded checkpoints contained no autoencoders.** Trainer state was written
  into `shared.pt`, which only rank 0 writes -- and in sharded mode rank 0 runs
  the backbone and owns no trainers, so it serialised `{}`. The run logged a
  successful checkpoint and the resume started from random weights. Trainer
  state and the delivery ledger now live in the rank files, written by the
  lowest-numbered rank that owns each autoencoder: one copy in replicated mode,
  every autoencoder in sharded mode.
- **A sharded data source lost its rank partition across a resume.** Sharding
  keyed off a counter that restarted at zero, so each rank came back on a
  different residue class: in a 64-sample reproduction, 28 rows were trained on
  twice and 27 never. Nothing detected it -- each rank's uid sequence stayed
  contiguous, so the delivery ledger read clean. Sharding is now a function of
  the global batch index, which is checkpointed.
- **The async runtime discarded in-flight activations on any early stop.** The
  producer pulled before checking its stop flag and the queue was drained twice,
  so a step budget or a preemption signal lost up to `queue_depth` batches --
  data already taken out of the source. The next resume found the producer ahead
  of the ledger and refused to start. The budget is now checked before the pull,
  and the queue is routed rather than discarded.
- **Resuming on an accelerator crashed.** Pending buffer rows are checkpointed
  on CPU and were restored there, so the next `torch.cat` mixed devices: a
  `RuntimeError` on CUDA, a segfault on MPS. The buffer now moves restored rows
  onto the device the live rows arrive on.
- **Replicated ranks could deadlock on ragged batches.** Nothing coupled the
  ranks' optimizer-step counts, so a row-dropping transform -- `SelectValidTokens`
  on ordinary padding -- left some ranks in a gradient all-reduce no other rank
  would reach, for the full hour of the default timeout. Replicas now agree on a
  step count before stepping; surplus rows wait in the buffer rather than being
  dropped.
- **A preemption signal reaching one rank wedged the job.** `fit()` broke on a
  per-rank flag, so the signalled rank walked into the checkpoint barrier while
  the others walked into the next all-reduce, and no checkpoint was written at
  all. The stop decision is now unanimous, and `DistributedContext.shutdown()`
  bounds its parting barrier so a rank unwinding an exception reports that
  exception instead of an unrelated timeout.
- **Producer batch size changed training results.** `ScaleToUnitNorm` and
  `RunningStandardize` tracked an EMA updated once per batch, which made
  `data.batch_size` -- a documented-inert autotuner knob -- a silent
  hyperparameter worth a 2.3x swing in input scale. Both now accumulate
  exactly-additive statistics, so the estimate depends on the rows seen and not
  on how they were grouped. Results are bitwise identical across batch sizes.
- **A misbehaving evaluator could corrupt training.** Mutation detection was off
  by default, covered parameters only, ignored the transform entirely, and
  reported rather than stopped. It is now on by default, covers parameters,
  buffers, transform statistics and feature counters, runs on the failure path
  too, freezes the transform during evaluation, and raises `EvaluationError`
  rather than letting the run checkpoint a corrupted model.
- **Dead-feature resampling diverged across replicas.** New dictionary rows were
  drawn from the global RNG, which is seeded `seed + rank` on purpose, so every
  replica got a different model and gradient averaging then averaged gradients
  of a model that existed on no rank. The draw now uses a rank-independent
  generator, and replicated buffers are averaged alongside gradients.
- **`keep_best` was a silent no-op.** `monitor` defaulted to `"loss"` while
  metric keys are namespaced by trainer, so `best.json` was never written and
  rotation deleted the best checkpoint. A bare monitor now resolves to the one
  namespaced metric that matches, names the candidates when ambiguous, and the
  marker survives a restart.
- **Smaller:** a non-finite activation no longer counts as a firing or poisons
  the feature counters; `TensorDataSource` raises instead of spinning forever
  when `drop_last` makes a batch impossible; an empty non-flat batch flattens to
  zero rows instead of raising `ZeroDivisionError`; the activation buffer warns
  when its geometry changed since the checkpoint; a sharded rank with no
  backbone can build its router.

### Changed

- **`copy_mode="checked"` is ~7x cheaper.** The fingerprint allocated two
  payload-sized float64 temporaries per consumer -- 576 MiB of scratch for a
  16 MiB payload -- and came to dominate the step it was checking. It is now two
  fused reductions, and sensitive to row reordering, which the old
  position-weighted sum was not.
- **Seven device synchronisations per optimizer step became one.** The gradient
  norm, L0, the loss, and every loss term were each read back individually, two
  of them inside the loss forward before `backward()`. With several
  autoencoders sharing one backbone pass those stalls are precisely the overlap
  the async runtime exists to create. They are now stacked into a single
  transfer, the dead-feature count is read when the mask is refreshed rather
  than every step, and the non-finite guard in `FeatureStatistics` is branchless.
  Measured on MPS with `TopKSAE`: 7.0 -> 1.0 per step.
- **The autotuner stops searching `data.batch_size` when a transform is
  stateful.** With the EMA replaced by exact accumulators the knob is now
  bitwise inert for stateless transforms, but a running normalisation still
  applies whatever estimate it held when a row arrived, so regrouping the same
  rows moves the early scaling by ~7e-3. The tuner drops the knob and says why,
  rather than tuning a run into slightly different results.
- **Every public submodule name is now reachable from the top level.** Whether
  `sf.ReconstructionMSE` or `sf.find_block_stack` worked came down to which
  module the name happened to live in. The first version of the enforcing test
  named five modules and so said nothing about the other twenty-three, where 44
  names had no top-level route at all; it now walks every module. Three genuine
  internals -- the queue sentinel and the two CLI entry points -- left their
  module's `__all__` rather than joining the public surface.
- **`ActivationProducer` and the runtimes have reprs.** The two objects you most
  want to look at from a REPL printed `<... object at 0x...>` while the queue
  they own printed properly.
- **`ActivationBatch` and `HookPoint` take their optional fields by keyword.**
  Nine and five positional arguments respectively were accepted and silently
  reorderable.
- **`ScaleToUnitNorm` and `RunningStandardize` no longer take `momentum`.** They
  accumulate exact running statistics instead; see above.
- **`BatchTopKSAE` under gradient averaging now warns.** Its sparsity is
  selected across the batch, so each replica competes only against its own rows
  and `W` ranks at batch `B` is genuinely not equivalent to one rank at batch
  `W*B`. The README states the exception rather than claiming otherwise.

### Simplification

Ahead of the version bump, a redundancy audit of all 15,600 source lines. Two of
its findings were bugs rather than excess:

- **The `runtime.queue_depth` inertness test was a no-op, and the tripwire
  guarding it said otherwise.** The test parametrised over two queue depths but
  the helper it called hardcoded `queue_depth=2` and ignored the argument, so
  both halves were byte-identical runs and the assertion measured determinism.
  The coverage check next to it kept a second, hand-written copy of the knob
  list, so it certified the knob as tested -- the exact failure its own
  docstring warns about. The list is now derived from the parametrize data.
- **`device="auto"` raised**, in four constructors, despite being the spelling
  the configuration schema documents and defaults to; each was calling
  `torch.device(...)` directly rather than the resolver. Separately `Experiment`
  resolved the device in two places and skipped it in four, so pinning
  `runtime.device` meant autotune measured throughput on one accelerator while
  the run used another.

Divergences removed, not merely deduplicated:

- `find_block_stack` returned the first match silently where its language-side
  twin warns. A Flux-style diffusion transformer has both `transformer_blocks`
  and `single_transformer_blocks`. Both now share one finder, so the diffusion
  path gains the ambiguity warning and a `stack=` selector.
- Three format-version checks had three phrasings and two exception types -- the
  trainer's raised `ConfigError` where the other two raised `CheckpointError`,
  so code catching the right one for a checkpoint still crashed on the trainer's.
- `WandbLogger.maybe_create` was a factory whose only guard could never fire,
  because the caller had already returned `NullLogger()` on non-main ranks. Its
  `**kwargs: Any` was also hiding a real type error at that call site: the
  config typed `wandb_mode` as `str` where the logger requires a `Literal`. Both
  fixed; an invalid mode is now caught when the config is written.

Removed, each verified to have no reference anywhere in the repository:

- 90 lines of zero-reference code -- `get_path`, `Profiler.merge`,
  `iter_configs`, `broadcast_tensors_`, three type aliases, `EvalHoldout.clear`,
  `accelerator_count`, `active_hook_names`, `Profiler.reset_peak_memory`, and
  `EvaluationSuite.add`.
- The scheduler's memory-budget and load-balancing subsystem, ~150 lines. Its
  `balance_trainers` implemented longest-processing-time bucketing that
  `plan_placement` never called -- placement assigns round-robin and ignores
  cost -- and `check_memory` / `suggest_queue_depth` were reachable only from
  their own unit tests. Nothing in the library, CLI, autotuner, or docs used any
  of it. If cost-aware placement is wanted it should arrive with the caller that
  needs it.
- `as_data_source` and `sweep_axes`, ~43 lines, neither with a caller.

Two flagged candidates were kept deliberately. `CosineSchedule` is
mathematically identical to `WarmupCosineSchedule` with `warmup_steps=0`, and
`IterableDataSource` cannot support exact resume -- but the first gives the most
common schedule a much better call site than the general form, and the second is
the only route for a custom iterable. Removing either would have improved the
line count and made the library worse.

### Fixed

- **Sharded placement hung on every rank before the first step.** Eight GPUs at
  100%, nothing in the log but the placement line, three times in a row.

  `BroadcastProducer` sends one tensor per entry in `hook_names`, so that tuple
  has to be identical and equally ordered on every rank. The fallback added
  earlier in this release -- so that a rank hosting no backbone could still
  build a router -- returned the hooks *this rank's own* autoencoders subscribe
  to. With two tapped layers and the autoencoders split across ranks, rank 0
  broadcast two tensors while each consumer rank expected one, and the job
  wedged inside the collective.

  Every distributed test used a single hook, so the lists agreed by accident and
  the mismatch could not arise. There is now one that splits two hooks across
  ranks, which is the ordinary shape for "many autoencoders, one backbone".

  There were two independent bugs here, and fixing the first was what made the
  second visible. With the hook lists agreed the run reached step 200 -- further
  than ever before -- and then hung at the checkpoint with an *empty* staging
  directory, which pinpoints the first `dist.barrier()` in `CheckpointManager`.

- **Coordination collectives raced the activation broadcast.** A barrier issued
  from the training loop while the producer thread is mid-broadcast on the same
  process group interleaves differently on different ranks. Checkpointing
  barriers three times, so it is the call that finds the race. `barrier()` now
  runs on the control group alongside the other coordination reductions, so the
  separation is structural rather than applied one call site at a time.

  The sharded + async + checkpointing combination had no coverage anywhere: the
  distributed tests that checkpoint were replicated, and the sharded ones did
  not checkpoint. It has one now.

### Fixed

- **Autotune measured a workload the run would not perform.** The probe router
  hardcoded `copy_mode="share"` while `runtime.copy_mode` is one of the four
  knobs the tuner searches, so every candidate measured the same thing and the
  choice came down to noise -- with `checked`, several times costlier, as likely
  a winner as `share`. The probe trainers were also built without the transform
  or the loss, so a row-dropping transform, which changes how fast the buffer
  fills and therefore the optimizer-step rate, was absent from the measurement
  meant to inform it. Both are copied now, deeply, so a probe cannot write into
  the live trainer's running statistics.

### Testing

- **Tests leaked registry state into each other.** The registries are
  module-level, and both the documentation snippets and one test file registered
  a custom SAE that stayed registered for everything that ran afterwards. It
  surfaced as a check that passed alone and failed in the full suite -- an order
  dependence that reads as a flake. An autouse fixture now restores every
  registry around each test, the module-scope registration moved inside the test
  that uses it, and `pytest-randomly` is a dev dependency so ordering is
  actually shuffled rather than assumed to be.

  Worth recording: `-p no:randomly` had been passed all session against a plugin
  that was never installed, so nothing was being shuffled and the flag was inert.

- **An evaluator whose schedule the run never reaches now says so.** `every`
  counts optimizer steps while `runtime.max_steps` counts producer steps, and
  the ratio depends on the buffer geometry -- so `every: 500` on a run that
  takes 56 optimizer steps simply never fires. Both shipped example configs had
  exactly that, and because the end-of-run evaluation still runs, the metrics
  appeared once and nothing looked wrong. Fixed in the configs, explained in
  Getting started where a reader meets it, and reported at the end of any run
  where it happens.

- **Registry names are documented and the list cannot drift.** A generated page
  enumerates all 44, and a test compares it against the live registries in both
  directions.

### Documentation

- **177 Sphinx cross-reference roles were rendering literally on the doc site**
  -- `:class:`HookPoint`` printed with its colons and backticks intact, on every
  API page. The docstrings are numpydoc and the role is numpydoc's syntax, so
  rewriting them in source would have fixed the site and spoiled `help()`, IDE
  tooltips, and any Sphinx build. A griffe extension converts them at build
  time instead, resolving each target against the object it appears in. The
  site now has 854 working cross-references and no literal roles, and
  `mkdocs build --strict` fails on a reference that no longer resolves.
- **Two new guides**: [Reading your results](docs/guides/reading-results.md),
  which says which of the ~50 emitted metrics answer a real question and which
  *combinations* mean something is wrong, and
  [Troubleshooting](docs/guides/troubleshooting.md), keyed by the text of the
  error messages the library actually raises.
- **API reference pages for every public module**, including the exception
  hierarchy, which had none. Four modules added last release -- interventions,
  the loss-recovered evaluator, feature examples, JumpReLU -- had docstrings the
  site never rendered because nothing listed them. A test now enforces coverage.
- **`SAEFLOW_LOG_LEVEL`** raises the log level and lifts the quieting of
  non-zero ranks. When a distributed job hangs, the rank you need to hear from
  is the one that got furthest, and editing code is not an option inside a
  queued job.
- `show_source` is off: the source is a click away on GitHub and its presence
  inline pushed the actual documentation below the fold.

### Added

- **Activation intervention.** `InterventionManager` replaces a hook's output
  mid-forward, with `zero_ablate` and `mean_ablate` built in. Reading
  activations says what a model represents; replacing them says what the model
  does with that representation, which is the question behind loss-recovered
  scores, ablation studies, and feature steering.
- **`LossRecoveredEvaluator`** — the metric every SAE paper reports and this
  library could not previously compute. Runs the backbone untouched, with the
  reconstruction spliced in, and with the layer ablated, and reports what
  fraction of the ablation's damage the reconstruction repairs. Reconstruction
  error says how close the autoencoder gets in activation space; this says
  whether the difference matters to the model, and the two come apart.
- **Invertible value transforms.** `ActivationTransform.apply_values` and
  `invert_values` separate a transform's value-changing part from its
  row-selecting part, so a reconstruction learned in normalised space can be
  mapped back and spliced into a running model at the right scale. Without it
  a loss-recovered score computed under any normalising transform would be
  meaningless.
- **`JumpReLUSAE`** (Rajamanoharan et al., 2024) — keeps a pre-activation only
  when it clears a learned per-feature threshold, and keeps it at full
  magnitude when it does. Strictly more expressive than ReLU, which must shrink
  every magnitude to buy sparsity and so cannot separate "absent" from "weakly
  present". The indicator's derivative is zero almost everywhere, so both
  `jump_relu` and `step` supply the paper's rectangular straight-through
  estimator.
- **`L0Penalty`** — penalises the *number* of active features rather than their
  magnitude, via the same estimator. `default_loss_for` now pairs it with
  JumpReLU automatically: an L1 term would reintroduce exactly the magnitude
  shrinkage a JumpReLU exists to avoid.
- **`FeatureExampleRecorder`** — keeps the top-activating inputs for every
  feature, with the sample and token that produced them. Training a dictionary
  is half the work; the other half is looking at it. It is an
  `ActivationConsumer` like any other, so it rides the same stream as the
  trainers instead of needing a second pass, and its memory is
  `top_k × d_sae` regardless of how long the stream runs.
- `EvalContext.hook_name`, so evaluators that run the backbone know where to
  intervene without reaching into the trainer.

## [0.1.0] - 2026-08-22

First public release.

### Fixed

- `SAE.W_enc` was non-contiguous under the default tied initialisation
  (`Tensor.clone()` preserves the transposed strides). NCCL/RCCL reject
  non-contiguous tensors, so any replicated multi-GPU run died on its first
  parameter broadcast. Gloo tolerated it, which is why the CPU distributed
  tests did not catch it; found on 8× MI210. `DistributedContext.broadcast_module_`
  now also stages non-contiguous tensors defensively.
- `AsyncActivationRuntime` waited out its 30-second join timeout whenever the
  consumer broke out of the stream early, because a producer blocked in
  `put()` on a full queue never observes the stop flag. The queue is now
  drained while joining.
- `ActivationProducer` pulled one batch past its step budget and discarded it,
  losing that batch on resume.
- `Experiment.from_config` seeded after constructing the autoencoders, so
  identical configurations could start from different weights.
- The cached dead-feature mask was not checkpointed, so a resumed run
  recomputed it off-cadence and diverged from an uninterrupted run.
- `FeatureStatistics` reduction was in place, double-counting on every
  reduction after the first.
- Collectives were issued on the compute device; gloo cannot run on MPS and
  will not fall back. They now route through `collective_device()`.
- Autotuning `data.batch_size` changed how much data a step-budgeted run saw;
  `runtime.max_steps` is now rescaled to preserve the sample budget.
- `parse_override` returned the string `"1e-4"` for `--set lr=1e-4`, because
  YAML 1.1 requires a decimal point in exponent notation.
- `HookPoint(index=...)` raised when the module returned a bare tensor, so the
  auto-generated language-model hooks (which specify `index=0` for the
  transformers 4.x tuple return) failed against transformers 5.x, where decoder
  layers return the tensor directly. The index is now ignored for tensor
  payloads and still enforced for payloads that cannot be indexed.
- `FeatureStatistics` allocated float64 accumulators, which Apple's MPS backend
  rejects outright, so every Apple-silicon GPU run failed at trainer
  construction. Accumulation now falls back to float32 on MPS.

- `TokenizedTextSource`, `SAE_REGISTRY`, and `EvalHoldout` were used throughout
  the README, guides, and examples but never exported from `saeflow`. All three
  are now public, and a test resolves every documented `sf.<name>` reference
  against the installed package so the docs cannot drift from the API again.

### Changed

- `EvalHoldout` uses a preallocated ring buffer instead of reallocating on
  every capture, and `ActivationBuffer` copies leftover rows rather than
  keeping a view that pins the whole released block.

Validated on 8 × AMD MI210 (ROCm 7.2.2, RCCL 2.27.7): a 3-hour continuous run
produced 2.55 billion activations and trained 10.19 billion across four
autoencoders, with a clean delivery ledger on every rank, 15 checkpoint
round-trips, live tensor storage unchanged from minute 14 to minute 178, and
throughput varying under 0.15%.

### Added

- **Activation layer** — frozen `ActivationBatch` with provenance (sample, token,
  timestep, patch grid); `HookManager` over arbitrary `nn.Module` trees; per-consumer
  `ActivationTransform`s; bounded `ActivationQueue` with real backpressure;
  `ActivationRouter` with a `DeliveryLedger` proving exactly-once delivery; synchronous
  and threaded asynchronous runtimes with identical batch sequences.
- **Backbones** — `GenericBackbone`, `CausalLMBackbone`, `BidirectionalLMBackbone`,
  `DiTBackbone` with seeded uniform / logit-normal / custom timestep samplers.
- **Autoencoders** — `VanillaSAE`, `TopKSAE`, `BatchTopKSAE`; unit-norm decoder
  constraint with parallel-gradient projection; dead-feature resampling;
  self-describing checkpoints.
- **Training** — `SAETrainer` owning transform, model, loss, optimizer, statistics, and
  evaluation schedule; composite losses with scheduled coefficients and the auxiliary
  top-k term; chunk-invariant `ActivationBuffer`; online `FeatureStatistics`.
- **Evaluation** — `Metric` / `Evaluator` split, ten built-in metrics, the `@evaluator`
  decorator, and an `EvaluationSuite` that isolates failures and RNG state.
- **Distributed** — replicated and sharded placement planning, gradient averaging with
  single-GPU-equivalent semantics, and header-based activation broadcast.
- **Infrastructure** — versioned checkpoints with exact resume, typed configuration with
  sweep expansion, console / JSONL / W&B logging, profiler, semantics-preserving
  autotuner, `saeflow` CLI, benchmarks, and Slurm launch scripts.

[Unreleased]: https://github.com/mbzuai-pai/saeflow/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/mbzuai-pai/saeflow/releases/tag/v0.1.0
