"""Every ``sf.Name`` the documentation shows must actually resolve.

Documentation drifts silently: a name gets renamed or was never exported, and
the README keeps promising it until a user hits the AttributeError. This test
extracts every dotted reference from the README, the guides, and the examples,
and resolves each one against the installed package.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

import saeflow

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [
    *sorted(ROOT.glob("*.md")),
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / "examples").glob("*.py")),
]

# `sf.foo` / `saeflow.foo`, capturing the dotted path but not a trailing dot or
# call parenthesis.
REFERENCE = re.compile(r"\b(?:sf|saeflow)\.([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)")

# Attribute names that belong to objects the reference chain cannot resolve
# statically -- instances built at runtime, not package attributes.
DYNAMIC_PREFIXES = (
    "SAETrainer.",  # methods shown on an instance
    "Experiment.",
)


def resolve(dotted: str) -> object:
    """Resolve a dotted path under ``saeflow``, by attribute then by import."""
    current: object = saeflow
    parts = dotted.split(".")
    for i, part in enumerate(parts):
        if hasattr(current, part):
            current = getattr(current, part)
            continue
        module_path = "saeflow." + ".".join(parts[: i + 1])
        current = importlib.import_module(module_path)
    return current


def collect() -> dict[str, list[str]]:
    """Return every documented reference, mapped to the files that use it."""
    found: dict[str, list[str]] = {}
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        for match in REFERENCE.finditer(text):
            dotted = match.group(1).rstrip(".")
            if dotted.startswith(DYNAMIC_PREFIXES):
                continue
            found.setdefault(dotted, []).append(str(path.relative_to(ROOT)))
    return found


def test_documentation_sources_were_found():
    assert len(SOURCES) > 10, "the glob found no documentation to check"


def test_every_documented_name_resolves():
    unresolved: list[str] = []
    for dotted, files in sorted(collect().items()):
        try:
            resolve(dotted)
        except (AttributeError, ImportError, ModuleNotFoundError):
            unresolved.append(f"saeflow.{dotted} (in {', '.join(sorted(set(files)))})")
    assert unresolved == [], "documentation references names that do not exist:\n  " + "\n  ".join(
        unresolved
    )


@pytest.mark.parametrize(
    "name",
    ["TokenizedTextSource", "SAE_REGISTRY", "Experiment", "SAETrainer", "TopKSAE", "evaluator"],
)
def test_headline_names_are_top_level(name):
    # These appear in the README's first code block; they have to be reachable
    # as `sf.<name>` without importing a submodule.
    assert hasattr(saeflow, name)
    assert name in saeflow.__all__


def test_every_public_module_appears_in_the_api_reference():
    """A module with no page is a module nobody can look up.

    Four modules added in one release -- interventions, the loss-recovered
    evaluator, feature examples, JumpReLU -- shipped with docstrings that the
    site never rendered, because nothing listed them.
    """
    import pkgutil
    import re

    documented: set[str] = set()
    for page in sorted((ROOT / "docs" / "api").glob("*.md")):
        documented |= set(re.findall(r"::: (saeflow[\w.]*)", page.read_text(encoding="utf-8")))

    missing = sorted(
        module.name
        for module in pkgutil.walk_packages(saeflow.__path__, "saeflow.")
        # Package __init__ modules are containers; private ones are not public.
        if module.name not in documented
        and not module.ispkg
        and "._" not in module.name
        and not module.name.rsplit(".", 1)[-1].startswith("_")
    )
    assert not missing, f"no API reference entry for {missing}"


def test_the_registry_page_lists_every_registered_name():
    """Configuration refers to components by string; the strings must be findable.

    The docs used 44 registry names by example -- ``{"name": "scale_to_unit_norm"}``,
    ``{"name": "warmup_cosine"}`` -- and enumerated none of them, so
    ``running_standardize``, ``drop_positions``, ``adamw`` and the rest were
    discoverable only by reading source.
    """
    page = (ROOT / "docs" / "api" / "registries.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"^- `([^`]+)`$", page, flags=re.M))

    registered: set[str] = set()
    for registry in (
        saeflow.SAE_REGISTRY,
        saeflow.TRANSFORMS,
        saeflow.LOSSES,
        saeflow.METRICS,
        saeflow.SCHEDULES,
        saeflow.OPTIMIZERS,
        saeflow.TIMESTEP_SAMPLERS,
    ):
        registered |= set(registry if isinstance(registry, dict) else registry.names())

    assert registered - listed == set(), (
        f"registered but undocumented: {sorted(registered - listed)}"
    )
    assert listed - registered == set(), (
        f"documented but not registered: {sorted(listed - registered)}"
    )


def _cli_surface() -> dict[str, set[str]]:
    """Return ``{subcommand: {flags}}`` by introspecting the real parser."""
    import argparse

    from saeflow.cli.main import build_parser

    surface: dict[str, set[str]] = {}
    for action in build_parser()._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue
        for name, sub in action.choices.items():
            surface[name] = {
                option
                for sub_action in sub._actions
                for option in sub_action.option_strings
                if option.startswith("--") and option != "--help"
            }
    return surface


def test_the_cli_page_documents_every_subcommand_and_flag():
    """A subcommand nobody wrote down is a subcommand nobody runs.

    ``saeflow eval`` shipped and was mentioned on no page at all; ``--resume``
    was undocumented while an entire guide was devoted to resuming. Both are
    invisible to a reader who never runs ``--help``, which is most readers.
    """
    page = (ROOT / "docs" / "api" / "cli.md").read_text(encoding="utf-8")
    missing: list[str] = []
    for command, flags in sorted(_cli_surface().items()):
        if f"saeflow {command}" not in page:
            missing.append(f"subcommand `saeflow {command}`")
        missing += [f"`saeflow {command} {flag}`" for flag in sorted(flags) if flag not in page]
    assert not missing, "the command line reference omits:\n  " + "\n  ".join(missing)


def test_every_shipped_config_and_example_is_referenced():
    """Shipping a file nothing points at is the same as not shipping it.

    All four examples and three of the six configurations were reachable only
    by browsing the repository, which a reader of the built site cannot do.
    """
    prose = "\n".join(
        p.read_text(encoding="utf-8") for p in (*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"))
    )
    orphans = [
        f"{directory}/{path.name}"
        for directory in ("configs", "examples")
        for path in sorted((ROOT / directory).iterdir())
        if not path.name.startswith(".") and f"{directory}/{path.name}" not in prose
    ]
    assert not orphans, f"shipped but referenced by no page: {orphans}"
