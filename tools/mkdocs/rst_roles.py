"""Render Sphinx cross-reference roles as mkdocstrings links.

The docstrings are numpydoc, and numpydoc's cross-reference syntax is the Sphinx
role: ``:class:`HookPoint```. mkdocstrings does not understand it, so 177 of them
were rendering literally on the doc site -- colons, role name, and backticks
included.

Rewriting them all into mkdocstrings syntax in the source would fix the site and
spoil everything else: ``help()``, IDE tooltips, and any Sphinx build all expect
the role. So the conversion happens here, at documentation-build time, and the
source stays idiomatic for the style it declares.

A bare target such as ``:attr:`values``` is resolved against the object whose
docstring it appears in, then that object's parent, then the module -- the same
places Sphinx would look. Anything that still does not resolve, and anything
under a private path, renders as plain code rather than as a link that would
404: a broken cross-reference is worse than an unlinked name.

The same extension also splits numpydoc's grouped parameter entries. griffe
expands ``a, b, c`` by copying the *first* name's annotation and default onto
every name in the group, which published ``VanillaSAE(dtype: int)`` as a
required argument when it is an optional ``DTypeLike | None``. Nineteen groups
were affected, including every autoencoder, every backbone, and ``RunConfig``.
The grouping is legitimate numpydoc and reads well in ``help()``, so it stays in
the source and is expanded here, where each name then matches its own parameter.
"""

from __future__ import annotations

import re
from typing import Any

from griffe import Extension, Object

ROLE = re.compile(r":(?:class|meth|func|attr|mod|data|exc|obj):`(?P<body>[^`]+)`")
_EXPLICIT = re.compile(r"(?P<text>[^<]+?)\s*<(?P<target>[^>]+)>")

# Sections whose entries name parameters, and so can be grouped.
_GROUPED_SECTIONS = ("Parameters", "Other Parameters")
# ``a, b, c`` or ``a, b : int`` at an entry's own indentation.
_GROUP = re.compile(
    r"^(?P<indent>[ \t]*)(?P<names>\*{0,2}\w+(?:\s*,\s*\*{0,2}\w+)+)(?P<type>\s*:.*)?$"
)


def _is_private(target: str) -> bool:
    return any(part.startswith("_") for part in target.split("."))


def _members(scope: Object | None) -> dict[str, Any]:
    """Return ``scope``'s members, or nothing if griffe cannot say yet.

    Extensions run while the package is still loading, so touching a member can
    force griffe to resolve an alias whose target does not exist yet. That is a
    reason to give up on one cross-reference, not to fail the build.
    """
    try:
        return dict(getattr(scope, "members", {}) or {})
    except Exception:
        return {}


def _resolve(scope: Object | None, parts: list[str]) -> str | None:
    """Walk ``parts`` down from ``scope``, returning the full path if it exists."""
    for part in parts:
        members = _members(scope)
        if part not in members:
            return None
        scope = members[part]
    try:
        return None if scope is None else scope.path
    except Exception:
        return None


def _qualify(target: str, obj: Object | None) -> str | None:
    """Return a documented path for ``target``, or ``None`` if there is none.

    A fully qualified ``saeflow.*`` target is taken at its word -- it is what the
    author wrote, and mkdocstrings knows the package. A relative one is looked up
    from the object outward, the way Sphinx would. Anything else --
    ``torch.nn.Module``, ``sys.argv``, a private helper -- renders as plain code:
    linking without checking turns each into a cross-reference that resolves to
    nothing, and a link to a 404 reads as a site defect rather than as prose.
    """
    if _is_private(target):
        return None
    parts = target.split(".")
    if parts[0] == "saeflow":
        return target
    scope = obj
    while scope is not None:
        if (found := _resolve(scope, parts)) is not None:
            return found
        try:
            scope = scope.parent
        except Exception:
            return None
    return None


def convert(text: str, obj: Object | None = None) -> str:
    """Return ``text`` with every Sphinx cross-reference role converted.

    Examples
    --------
    >>> convert("see :meth:`~saeflow.Experiment.fit`")
    'see [fit][saeflow.Experiment.fit]'
    >>> convert("see :func:`the docs <saeflow.build_runtime>`")
    'see [the docs][saeflow.build_runtime]'
    >>> convert("see :class:`torch.nn.Module`")
    'see `torch.nn.Module`'
    >>> convert("see :func:`saeflow._internal.flags.set_strict`")
    'see `saeflow._internal.flags.set_strict`'
    >>> convert("see :attr:`values`")
    'see `values`'
    >>> convert("no roles here")
    'no roles here'
    """

    def replace(match: re.Match[str]) -> str:
        body = match.group("body").strip()
        explicit = _EXPLICIT.fullmatch(body)
        if explicit:
            text, target = explicit.group("text").strip(), explicit.group("target").strip()
            resolved = _qualify(target, obj)
            return f"[{text}][{resolved}]" if resolved else f"`{text}`"
        short = body.startswith("~")
        target = body.removeprefix("~")
        label = target.rsplit(".", 1)[-1] if short else target
        resolved = _qualify(target, obj)
        return f"[{label}][{resolved}]" if resolved else f"`{label}`"

    return ROLE.sub(replace, text)


def ungroup(text: str) -> str:
    """Return ``text`` with each grouped parameter entry split into one per name.

    ``dtype, device`` followed by one description becomes two entries carrying
    that description. A group written with an explicit shared type keeps the
    type on every name, which is what numpydoc means by the form. Anything
    outside a parameter section is returned untouched, including prose that
    happens to contain a comma.

    The cases live in ``tests/unit/test_docs_tooling.py`` rather than here: a
    doctest of this function has to print numpydoc section headers, and the
    formatter reads those as headers of *this* docstring and inserts blank
    lines into the expected output.
    """
    lines = text.splitlines()
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        out.append(line)
        index += 1
        if line.strip() not in _GROUPED_SECTIONS:
            continue
        if index >= len(lines) or set(lines[index].strip()) != {"-"}:
            continue
        out.append(lines[index])
        index += 1
        index = _expand_section(lines, index, out)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _expand_section(lines: list[str], index: int, out: list[str]) -> int:
    """Copy one parameter section into ``out``, ungrouping it. Return the new index."""
    entry_indent: int | None = None
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if stripped:
            # A dashed line means the entry just emitted was really a title.
            if set(stripped) == {"-"} and out and out[-1].strip():
                return index
            if entry_indent is None:
                entry_indent = indent
            if indent < entry_indent:
                return index
        match = _GROUP.match(line) if stripped and indent == entry_indent else None
        if match is None:
            out.append(line)
            index += 1
            continue
        body, blanks, index = _take_body(lines, index + 1, indent)
        suffix = match.group("type") or ""
        for name in match.group("names").split(","):
            out.append(f"{match.group('indent')}{name.strip()}{suffix}")
            out.extend(body)
        # The blank lines closing a group belong to it once, not once per name:
        # dropping them would weld the next section header onto the last entry.
        out.extend(blanks)
    return index


def _take_body(lines: list[str], index: int, entry_indent: int) -> tuple[list[str], list[str], int]:
    """Split one entry's description from the blank lines that close it."""
    start = index
    while index < len(lines):
        line = lines[index]
        if line.strip() and len(line) - len(line.lstrip()) <= entry_indent:
            break
        index += 1
    body = lines[start:index]
    while body and not body[-1].strip():
        body.pop()
    return body, lines[start + len(body) : index], index


class SphinxRoles(Extension):
    """Convert Sphinx roles in every docstring griffe loads."""

    def on_instance(self, *, obj: Object, **kwargs: Any) -> None:
        """Rewrite this object's docstring in place."""
        if obj.docstring is not None:
            obj.docstring.value = ungroup(convert(obj.docstring.value, obj))
