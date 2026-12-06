"""The documentation build rewrites docstrings; the rewrites must be faithful.

Two corrections happen at build time, in ``tools/mkdocs/rst_roles.py``, so that
the source can stay idiomatic numpydoc. Both are invisible in the test suite
unless something checks them here: a fault would surface only as wrong prose on
a page nobody diffs.
"""

from __future__ import annotations

import doctest
import importlib
import inspect
import pkgutil
import re
import sys
import textwrap
from pathlib import Path

import pytest

import saeflow

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "mkdocs"))
import rst_roles

GROUP = re.compile(r"^(\*{0,2}\w+)(?:\s*,\s*\*{0,2}\w+)+(\s*:.*)?$")


def _docstrings():
    """Yield every docstring the documentation build will touch."""
    for module in pkgutil.walk_packages(saeflow.__path__, "saeflow."):
        try:
            loaded = importlib.import_module(module.name)
        except Exception:  # pragma: no cover - optional dependency
            continue
        for obj in (loaded, *vars(loaded).values()):
            doc = getattr(obj, "__doc__", None)
            if isinstance(doc, str) and doc.strip():
                yield getattr(obj, "__name__", module.name), inspect.cleandoc(doc)


def _parameter_entries(doc: str) -> list[str]:
    """Return the entry lines of a docstring's Parameters section."""
    match = re.search(
        r"\n(\s*)Parameters\n\s*-{3,}\n(.*?)(?=\n\s*\w[\w ]*\n\s*-{3,}\n|\Z)", doc, re.S
    )
    if not match:
        return []
    return [
        line
        for line in textwrap.dedent(match.group(2)).splitlines()
        if line.strip() and not line[:1].isspace()
    ]


def test_the_extension_doctests_pass():
    results = doctest.testmod(rst_roles, verbose=False)
    assert results.failed == 0, f"{results.failed} of {results.attempted} doctests failed"


def test_no_grouped_parameter_entry_reaches_griffe():
    """griffe types a group by its *first* member, and is wrong for the rest.

    ``VanillaSAE`` published ``dtype`` and ``device`` as required ``int``
    arguments -- they are optional ``DTypeLike | None`` and ``DeviceLike |
    None`` -- because they shared an entry with ``d_model``. Nineteen groups
    were affected, spanning every autoencoder, every backbone, ``RunConfig``,
    and the evaluators.
    """
    survivors: list[str] = []
    for name, doc in _docstrings():
        survivors += [
            f"{name}: {entry}"
            for entry in _parameter_entries(rst_roles.ungroup(doc))
            if GROUP.match(entry.strip())
        ]
    assert not survivors, "grouped parameter entries survived ungrouping:\n  " + "\n  ".join(
        survivors
    )


def test_ungrouping_preserves_the_documented_names():
    """Splitting an entry must not invent, drop, or reorder a parameter."""

    def names(doc: str) -> list[str]:
        found: list[str] = []
        for entry in _parameter_entries(doc):
            found += [p.strip().lstrip("*") for p in entry.split(":", 1)[0].split(",")]
        return found

    for name, doc in _docstrings():
        assert names(rst_roles.ungroup(doc)) == names(doc), f"{name} lost or gained a parameter"


def test_ungrouping_is_idempotent():
    for name, doc in _docstrings():
        once = rst_roles.ungroup(doc)
        assert rst_roles.ungroup(once) == once, f"{name} changes on a second pass"


def _lines(*rows: str) -> str:
    return "\n".join(rows)


PARAMETERS = ("Parameters", "----------")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            _lines(*PARAMETERS, "dtype, device", "    See SAE."),
            _lines(*PARAMETERS, "dtype", "    See SAE.", "device", "    See SAE."),
            id="splits-a-group",
        ),
        pytest.param(
            _lines(*PARAMETERS, "x1, x2 : array_like", "    Inputs."),
            _lines(*PARAMETERS, "x1 : array_like", "    Inputs.", "x2 : array_like", "    Inputs."),
            id="keeps-a-shared-type-on-every-name",
        ),
        pytest.param(
            _lines(*PARAMETERS, "a, b", "    Both.", "", "Examples", "--------"),
            _lines(*PARAMETERS, "a", "    Both.", "b", "    Both.", "", "Examples", "--------"),
            id="closing-blank-line-is-emitted-once",
        ),
        pytest.param(
            _lines(*PARAMETERS, "solo", "    One."),
            _lines(*PARAMETERS, "solo", "    One."),
            id="single-name-entry-untouched",
        ),
        pytest.param(
            # A comma in prose is not an entry: it is indented under one.
            _lines(*PARAMETERS, "x", "    Takes a, b, or c."),
            _lines(*PARAMETERS, "x", "    Takes a, b, or c."),
            id="comma-in-a-description",
        ),
        pytest.param(
            # Only parameter sections group; a Returns tuple must survive.
            _lines("Returns", "-------", "low, high", "    A range."),
            _lines("Returns", "-------", "low, high", "    A range."),
            id="returns-section-untouched",
        ),
        pytest.param("no sections at all", "no sections at all", id="no-sections"),
    ],
)
def test_ungrouping_leaves_everything_else_alone(text, expected):
    assert rst_roles.ungroup(text) == expected
