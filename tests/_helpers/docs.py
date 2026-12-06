"""Shared extraction of code snippets from the documentation.

Two tests read the same blocks for different purposes -- one executes them, one
checks their call signatures statically -- and a second copy of the fence regex
would drift from the first.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from pathlib import Path

import saeflow

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]

# A fenced python block, plus whatever preceded it on the previous line.
BLOCK = re.compile(r"(?:(?P<marker><!--\s*skip:[^>]*-->)\s*\n)?```python\n(?P<code>.*?)```", re.S)


@dataclass(frozen=True)
class Snippet:
    """One fenced block extracted from a documentation page."""

    path: Path
    line: int
    code: str
    skip: str | None

    @property
    def id(self) -> str:
        """A pytest-friendly identifier naming the file and line."""
        return f"{self.path.relative_to(ROOT)}:{self.line}"


def collect_snippets() -> list[Snippet]:
    """Return every python block in the documentation, skipped ones included."""
    out: list[Snippet] = []
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        for match in BLOCK.finditer(text):
            marker = match.group("marker")
            reason = None
            if marker:
                reason = marker.split("skip:", 1)[1].rstrip("->").strip() or "unspecified"
            out.append(
                Snippet(
                    path=path,
                    line=text[: match.start()].count("\n") + 1,
                    code=match.group("code"),
                    skip=reason,
                )
            )
    return out


def resolve_saeflow(dotted: str) -> object:
    """Resolve a dotted path under ``saeflow``, by attribute then by import."""
    current: object = saeflow
    parts = dotted.split(".")
    for index, part in enumerate(parts):
        if hasattr(current, part):
            current = getattr(current, part)
            continue
        current = importlib.import_module("saeflow." + ".".join(parts[: index + 1]))
    return current
