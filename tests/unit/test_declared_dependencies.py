"""Everything the test suite imports at module scope must be declared.

A developer machine has every extra installed, so a test that imports an
undeclared package passes there and fails in a clean environment. That is what
happened on this project's first CI run: ``test_docs_tooling.py`` imports
``griffe``, which lived only in the ``docs`` extra, and all three Python versions
failed at collection while the local suite was green.

The check is static, so it needs none of the packages it reasons about.
"""

from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
#: Directories whose module-level imports must be satisfied by a ``[dev]`` install.
SCANNED = ("tests", "tools", "benchmarks")


def _declared() -> set[str]:
    """Return every distribution a ``pip install -e '.[dev]'`` would provide."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = [*project["dependencies"], *project["optional-dependencies"]["dev"]]
    names = set()
    for requirement in requirements:
        name = requirement.split(">")[0].split("<")[0].split("=")[0].split("[")[0]
        names.add(name.strip().lower().replace("-", "_"))
    # Distributions whose import name differs from the name on PyPI.
    names |= {"yaml", "pytest_randomly", "pytest_cov", "pytest_timeout"}
    return names


def _module_level_imports(path: Path) -> set[str]:
    """Return top-level packages imported at a module's own scope.

    Imports nested inside a function or a ``try`` are deliberate deferrals -- the
    package is optional and the code handles its absence -- so only imports that
    run at collection time count.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def _sources() -> list[Path]:
    return sorted(p for directory in SCANNED for p in (ROOT / directory).rglob("*.py"))


def test_the_scan_found_something_to_scan():
    assert len(_sources()) > 20


@pytest.mark.parametrize("path", _sources(), ids=lambda p: str(p.relative_to(ROOT)))
def test_every_module_level_import_is_installed_by_the_dev_extra(path):
    # First-party packages in this repository, importable because the checkout is
    # on sys.path rather than because anything installed them.
    first_party = {"saeflow", "tests", "tools", "benchmarks", "scripts", "rst_roles"}
    declared = _declared() | first_party
    stdlib = sys.stdlib_module_names
    undeclared = sorted(
        name
        for name in _module_level_imports(path)
        if name not in stdlib and name.lower().replace("-", "_") not in declared
    )
    assert not undeclared, (
        f"{path.relative_to(ROOT)} imports {undeclared} at module scope, which "
        "`pip install -e '.[dev]'` does not provide. Either add it to the dev "
        "extra, or move the import inside the function that needs it."
    )
