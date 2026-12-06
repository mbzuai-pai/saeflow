# Errors

Every exception SAEFlow raises derives from `SAEFlowError`, so a caller that
wants to catch "anything from this library" can, and every one also derives from
the built-in that best describes it -- `ConfigError` is a `ValueError`,
`CheckpointError` is a `RuntimeError` -- so a caller that already handles the
built-in keeps working.

::: saeflow.SAEFlowError

::: saeflow.ConfigError

::: saeflow.ShapeError

::: saeflow.HookError

::: saeflow.ActivationLossError

::: saeflow.BackpressureTimeout

::: saeflow.CheckpointError

::: saeflow.DistributedError

::: saeflow.EvaluationError
