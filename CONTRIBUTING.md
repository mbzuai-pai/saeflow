# Contributing to SAEFlow

## Setup

```bash
git clone https://github.com/mbzuai-pai/saeflow
cd saeflow
make install-dev     # editable install with dev extras + pre-commit hooks
make test            # full CPU suite
```

Python ≥ 3.11. A dedicated environment is recommended:

```bash
conda create -n saeflow python=3.11 && conda activate saeflow
pip install -e ".[dev,docs]"
```

## Before opening a pull request

```bash
make format      # ruff format + ruff check --fix
make lint        # ruff format --check + ruff check
make typecheck   # pyright over the public package
make test        # everything, including the multi-process gloo tests
```

CI runs the same commands on Python 3.11, 3.12, and 3.13, plus a docs build and a
wheel-import check. `pre-commit install` runs the fast subset on every commit.

## Standards

- **Typing.** Every public function and method is annotated. `pyright` runs in
  `standard` mode over `src/saeflow` and must report zero errors.
- **Docstrings.** NumPy style, on every public class, function, and method. The
  `test_every_public_class_and_function_has_a_docstring` test enforces this.
- **Naming.** Follow PyTorch where an equivalent exists: `forward()`, `train()`, `eval()`,
  `state_dict()`, `load_state_dict()`, `to()`.
- **Public/private.** Anything under `saeflow._internal.*` is private. Adding a name to
  `saeflow.__all__` is a public-API commitment.
- **Formatting.** `ruff format`, 100 columns.

## Testing

| Directory | Contains |
| --- | --- |
| `tests/unit/` | one module under test, no I/O |
| `tests/integration/` | assembled subsystems, including the invariants |
| `tests/distributed/` | multi-process gloo tests (`-m distributed`) |
| `tests/regression/` | fixed-seed numerical values |

New behaviour needs a test. New *guarantees* need a test in
`tests/integration/test_invariants.py`, which is the executable form of the contract:

1. every activation reaches every consumer exactly once;
2. no duplication or loss, including under backpressure;
3. one consumer cannot affect another;
4. resume reproduces an uninterrupted run bitwise;
5. distributed matches single-process;
6. execution knobs cannot change training;
7. an evaluator failure cannot corrupt training;
8. fixed-seed runs stay numerically stable.

### Regression values

`tests/regression/golden_v1.json` pins the numbers a short training run produces.
Regenerate deliberately, never reflexively:

```bash
SAEFLOW_UPDATE_GOLDEN=1 pytest tests/regression
```

and record in `CHANGELOG.md` *why* the numbers moved. A silent update defeats the test's
only purpose.

### Strict mode

Develop with strict checks on. The router then verifies that no consumer mutates a shared
activation buffer, and evaluation verifies that no evaluator mutates the model:

```bash
SAEFLOW_STRICT=1 pytest
```

## Adding a component

Backbones, autoencoders, losses, metrics, schedules, and transforms are registered by
name so configuration files can address them:

```python
@sf.SAE_REGISTRY.register("mysae")
class MySAE(sf.SAE):
    def activate(self, pre_activation): ...
```

Extend `get_config()` for anything a checkpoint must rebuild.

## Public API changes

The API is stable from 1.0. Until then, breaking changes go in `CHANGELOG.md` under
`Unreleased`. After 1.0: deprecate with a `DeprecationWarning`, keep the old name for at
least one minor release, document the migration in `docs/guides/migration.md`, and remove
only in a major release.

Bump `format_version` / `schema_version` when a serialised layout changes incompatibly,
and keep the reader able to load older versions.

## Releasing

**Simplify before you bump.** Every version bump is preceded by a reduction pass, not
just a feature freeze. New code arrives in the shape that made it work; it leaves in the
shape someone else can read. The pass asks:

- What is now duplicated? Two functions that drifted apart, a helper reimplemented
  inline, the same validation in three constructors.
- What can be deleted outright? Options nobody uses, abstractions with one
  implementation, defensive branches for states that cannot occur.
- What is doing less than its API suggests? A class that could be a function; a
  function that could be a default argument.
- Does the diff since the last tag *add* lines faster than it adds capability?

`make lint typecheck test` must stay green through the pass — a simplification that
changes behaviour is a refactor, and it needs its own justification.

Then:

1. Run the simplification pass and commit it separately, so the release diff shows
   what shrank.
2. Update `CHANGELOG.md`.
3. Bump `src/saeflow/_version.py`.
4. Tag `vX.Y.Z` and publish a GitHub release; the release workflow builds, verifies that
   the tag matches the package version, and publishes to PyPI.
