# API reference

Everything under `saeflow.*` is public. Everything under `saeflow._internal.*` is private
and may change in any release.

## The nine names the design promises

::: saeflow.Experiment
    options: {members: false}

::: saeflow.SAETrainer
    options: {members: false}

::: saeflow.SAE
    options: {members: false}

::: saeflow.ActivationBatch
    options: {members: false}

::: saeflow.ActivationConsumer
    options: {members: false}

::: saeflow.BackboneAdapter
    options: {members: false}

::: saeflow.HookPoint
    options: {members: false}

::: saeflow.Metric
    options: {members: false}

::: saeflow.Evaluator
    options: {members: false}

## By area

- [Activation](activation.md) — batches, hooks, transforms, routing, runtimes
- [Backbone](backbone.md) — adapters and timestep samplers
- [SAE](sae.md) — autoencoder architectures
- [Training](training.md) — trainers, losses, schedules, statistics
- [Evaluation](evaluation.md) — metrics and evaluators
- [Distributed](distributed.md) — context, placement, transport
- [Infrastructure](infrastructure.md) — config, checkpoints, logging, profiling
