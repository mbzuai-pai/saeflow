"""Shared pytest fixtures."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pytest
import torch

import saeflow as sf

# Keep tests deterministic and single-threaded: thread-count jitter is the most
# common source of flaky numerical comparisons on CI runners.
torch.set_num_threads(1)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def _deterministic() -> None:
    """Reset global RNG state before every test."""
    import saeflow as sf

    sf.seed_everything(1234)


@pytest.fixture(autouse=True)
def _strict_off() -> None:
    """Start each test with strict mode off, whatever the previous test set."""
    import saeflow as sf

    sf.set_strict(False)


@pytest.fixture
def toy_backbone():
    """A seeded generic backbone over a small MLP."""
    from tests._helpers.models import toy_backbone as _build

    return _build()


@pytest.fixture
def toy_source():
    """A deterministic, infinite tensor source."""
    from tests._helpers.models import toy_source as _build

    return _build()


@pytest.fixture
def make_trainer():
    """Factory returning a small, fast :class:`~saeflow.SAETrainer`."""
    import saeflow as sf

    def _make(
        name: str = "sae",
        *,
        hook: str = "hidden",
        d_model: int = 32,
        d_sae: int = 64,
        k: int = 4,
        batch_size: int = 16,
        seed: int = 0,
        **kwargs,
    ) -> sf.SAETrainer:
        torch.manual_seed(seed)
        return sf.SAETrainer(
            name,
            hook,
            sf.TopKSAE(d_model, d_sae, k=k),
            batch_size=batch_size,
            buffer_capacity=kwargs.pop("buffer_capacity", batch_size * 2),
            **kwargs,
        )

    return _make


@pytest.fixture(autouse=True)
def _isolate_registries():
    """Undo any registration a test performs.

    The registries are module-level, so a test (or a documentation snippet run
    as one) that registers a custom SAE leaves the name behind for everything
    that runs afterwards. That made the registry-documentation check pass on its
    own and fail in the full suite -- an order dependence that would have been
    read as a flake rather than as the leak it is.
    """
    registries = [
        sf.SAE_REGISTRY,
        sf.TRANSFORMS,
        sf.LOSSES,
        sf.METRICS,
        sf.SCHEDULES,
        sf.TIMESTEP_SAMPLERS,
    ]
    saved = [dict(registry.items()) for registry in registries]
    optimizers = dict(sf.OPTIMIZERS)
    yield
    for registry, entries in zip(registries, saved, strict=True):
        registry._items.clear()
        registry._items.update(entries)
    sf.OPTIMIZERS.clear()
    sf.OPTIMIZERS.update(optimizers)


@pytest.fixture(autouse=True)
def _isolate_root_logger():
    """Undo any global logging configuration a test performs.

    ``configure_logging`` sets ``propagate = False`` on the ``saeflow`` logger so
    an application's own handlers do not double-print. That is right in
    production and poison in a test session: ``caplog`` captures by propagation,
    so once one test calls it, every later test that asserts on log output sees
    nothing. Deterministic file ordering hid this; shuffling surfaced it
    immediately.
    """
    logger = logging.getLogger("saeflow")
    level, propagate = logger.level, logger.propagate
    handlers = list(logger.handlers)
    yield
    logger.setLevel(level)
    logger.propagate = propagate
    logger.handlers[:] = handlers
