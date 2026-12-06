"""Global runtime flags.

Flags trade safety checks against throughput. They never change training
semantics -- only how aggressively SAEFlow verifies its own invariants.
"""

from __future__ import annotations

import os

__all__ = ["set_strict", "strict_enabled"]

_STRICT: bool | None = None


def strict_enabled() -> bool:
    """Return whether strict invariant checking is active.

    Strict mode is enabled by setting the ``SAEFLOW_STRICT`` environment
    variable to ``1``/``true``/``yes``, or by calling :func:`set_strict`. It
    makes the router verify that no consumer mutates a shared activation
    buffer, at the cost of one checksum per routed batch.

    Returns
    -------
    bool
        ``True`` when strict checks should run.
    """
    global _STRICT
    if _STRICT is None:
        _STRICT = os.environ.get("SAEFLOW_STRICT", "").strip().lower() in {"1", "true", "yes"}
    return _STRICT


def set_strict(value: bool) -> None:
    """Enable or disable strict invariant checking process-wide.

    Parameters
    ----------
    value
        The new strict-mode setting.
    """
    global _STRICT
    _STRICT = bool(value)
