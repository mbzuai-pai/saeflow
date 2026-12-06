"""Every documented call must bind against the real signature.

The name check next door catches a rename. It does not catch a *keyword* that
was renamed, removed, or never existed -- the reader still gets a TypeError, and
for a snippet that cannot run in CI (one that downloads a model, say) nothing
else would notice. This binds each documented call's arguments against
``inspect.signature`` without executing anything, so the flagship examples stay
covered even while they are skipped.
"""

from __future__ import annotations

import ast
import inspect
from typing import Any

import pytest
from tests._helpers.docs import collect_snippets, resolve_saeflow


def _dotted(node: ast.expr) -> str | None:
    """Return ``sf.a.b`` as ``a.b``, or ``None`` if this is not an sf reference."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in {"sf", "saeflow"} or not parts:
        return None
    return ".".join(reversed(parts))


def _calls() -> list[tuple[str, str, ast.Call]]:
    found: list[tuple[str, str, ast.Call]] = []
    for snippet in collect_snippets():
        try:
            tree = ast.parse(snippet.code)
        except SyntaxError:  # reported by the parse test next door
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (dotted := _dotted(node.func)):
                found.append((snippet.id, dotted, node))
    return found


CALLS = _calls()


def test_calls_were_found():
    assert len(CALLS) > 30, f"only found {len(CALLS)} documented calls; the extractor is broken"


@pytest.mark.parametrize(
    ("origin", "dotted", "node"),
    CALLS,
    ids=[f"{origin} {dotted}" for origin, dotted, _ in CALLS],
)
def test_documented_call_binds(origin: str, dotted: str, node: ast.Call):
    target = resolve_saeflow(dotted)
    if not callable(target):
        pytest.skip(f"{dotted} is not callable")
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):  # pragma: no cover - builtins without signatures
        pytest.skip(f"{dotted} has no introspectable signature")

    if any(isinstance(a, ast.Starred) for a in node.args) or any(
        kw.arg is None for kw in node.keywords
    ):
        pytest.skip("call uses unpacking, so the arguments are not statically known")

    positional: list[Any] = [None] * len(node.args)
    keywords = {kw.arg: None for kw in node.keywords if kw.arg}
    try:
        signature.bind_partial(*positional, **keywords)
    except TypeError as exc:
        pytest.fail(
            f"{origin}: sf.{dotted}{signature} does not accept the documented arguments "
            f"({', '.join(keywords) or 'positional only'}): {exc}"
        )
