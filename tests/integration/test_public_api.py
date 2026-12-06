"""The public API surface."""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import pytest

import saeflow as sf


def test_blueprint_names_are_exported():
    # The names the design document promises at the top level.
    for name in (
        "Experiment",
        "BackboneAdapter",
        "HookPoint",
        "ActivationBatch",
        "ActivationConsumer",
        "SAE",
        "SAETrainer",
        "Metric",
        "Evaluator",
    ):
        assert hasattr(sf, name), name


def test_all_entries_resolve():
    missing = [name for name in sf.__all__ if not hasattr(sf, name)]
    assert missing == []


def test_all_has_no_duplicate_entries():
    # Named for what it checks. It was called test_all_is_sorted_within_its_sections
    # and checked only uniqueness, so nothing anywhere verified the ordering it
    # claimed -- and __all__ is not in fact sorted.
    duplicates = sorted({name for name in sf.__all__ if sf.__all__.count(name) > 1})
    assert not duplicates, f"duplicate entries in __all__: {duplicates}"


def test_version_is_a_release_string():
    parts = sf.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


def test_public_modules_import_independently():
    # Import order must not matter: a circular import between subpackages would
    # only show up when one of them is imported first.
    for module in (
        "saeflow.activation",
        "saeflow.backbone",
        "saeflow.checkpoint",
        "saeflow.config",
        "saeflow.data",
        "saeflow.distributed",
        "saeflow.evaluation",
        "saeflow.logging",
        "saeflow.profiling",
        "saeflow.sae",
        "saeflow.scheduler",
        "saeflow.training",
    ):
        importlib.import_module(module)


def test_every_public_class_and_function_has_a_docstring():
    undocumented = []
    for name in sf.__all__:
        obj = getattr(sf, name)
        is_documentable = inspect.isclass(obj) or inspect.isfunction(obj)
        if is_documentable and not (obj.__doc__ or "").strip():
            undocumented.append(name)
    assert undocumented == []


def test_public_methods_of_core_classes_are_documented():
    undocumented = []
    for cls in (sf.SAETrainer, sf.Experiment, sf.SAE, sf.ActivationRouter, sf.ActivationBatch):
        for name, member in inspect.getmembers(cls):
            if name.startswith("_") or not callable(member):
                continue
            if (
                getattr(member, "__module__", "").startswith("saeflow")
                and not (member.__doc__ or "").strip()
            ):
                undocumented.append(f"{cls.__name__}.{name}")
    assert undocumented == []


def test_internal_modules_are_not_reexported():
    leaked = [name for name in sf.__all__ if name.startswith("_") and name != "__version__"]
    assert leaked == []


def test_every_submodule_is_importable():
    failures = []
    for info in pkgutil.walk_packages(sf.__path__, prefix="saeflow."):
        try:
            importlib.import_module(info.name)
        except ImportError as exc:  # pragma: no cover - surfaces a real breakage
            failures.append(f"{info.name}: {exc}")
    assert failures == []


@pytest.mark.parametrize(
    "protocol", [sf.ActivationConsumer, sf.BackboneAdapter, sf.Logger, sf.DataSource]
)
def test_protocols_are_runtime_checkable(protocol):
    assert hasattr(protocol, "_is_runtime_protocol")


def _public_modules() -> list[str]:
    """Every non-private module under ``saeflow``."""
    return [
        module.name
        for module in pkgutil.walk_packages(sf.__path__, "saeflow.")
        if not module.ispkg
        and "._" not in module.name
        and not module.name.rsplit(".", 1)[-1].startswith("_")
    ]


@pytest.mark.parametrize("module", _public_modules())
def test_every_public_submodule_name_is_reachable_from_the_top_level(module):
    """One import path, not two.

    Whether ``sf.ReconstructionMSE`` or ``sf.find_block_stack`` worked came down
    to which module the name happened to live in -- transforms were 9/11
    exported, losses 6/10, metrics 3/15, and 44 names across 23 modules had no
    top-level route at all. A reader cannot learn that rule; they can only hit
    it.

    A name that should not be public belongs out of its module's ``__all__``,
    not in a hand-kept exception list here. An earlier version of this test
    named five modules and so enforced nothing about the other twenty-three.
    """
    names = getattr(importlib.import_module(module), "__all__", [])
    missing = [name for name in names if not hasattr(sf, name)]
    assert not missing, f"{module} exports {missing} that saeflow does not re-export"
