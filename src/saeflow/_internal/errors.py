"""Exception hierarchy.

Every error raised deliberately by SAEFlow derives from :class:`SAEFlowError`,
so downstream code can catch library failures without catching unrelated
:class:`Exception` instances.
"""

from __future__ import annotations

__all__ = [
    "ActivationLossError",
    "BackpressureTimeout",
    "CheckpointError",
    "ConfigError",
    "DistributedError",
    "EvaluationError",
    "HookError",
    "SAEFlowError",
    "ShapeError",
    "require_supported_version",
]


class SAEFlowError(Exception):
    """Base class for every error raised by SAEFlow."""


class ConfigError(SAEFlowError, ValueError):
    """A configuration value is missing, malformed, or mutually inconsistent."""


class ShapeError(SAEFlowError, ValueError):
    """A tensor has an unexpected shape, dtype, or device."""


class HookError(SAEFlowError, RuntimeError):
    """A hook point could not be resolved or fired as expected."""


class ActivationLossError(SAEFlowError, RuntimeError):
    """The runtime detected dropped or duplicated activations.

    Raised only by invariant checks; SAEFlow never drops activations silently,
    so this signals a bug in a custom component or in the library itself.
    """


class BackpressureTimeout(SAEFlowError, TimeoutError):  # noqa: N818 - mirrors TimeoutError
    """A bounded queue stayed full (or empty) past its timeout."""


class EvaluationError(SAEFlowError, RuntimeError):
    """An evaluator changed state it was only supposed to read."""


class CheckpointError(SAEFlowError, RuntimeError):
    """A checkpoint could not be written, read, or migrated."""


class DistributedError(SAEFlowError, RuntimeError):
    """A collective operation failed or ranks disagree about the plan."""


def require_supported_version(found: int, supported: int, *, what: str, source: object) -> None:
    """Raise if a file was written by a newer SAEFlow than this one.

    Three call sites had three phrasings of this message and two different
    exception types -- one raised :class:`ConfigError`, the others
    :class:`CheckpointError` -- so a caller catching the right one for a
    checkpoint still crashed on the trainer's copy.

    Parameters
    ----------
    found
        The format version recorded in the file.
    supported
        The highest version this SAEFlow understands.
    what
        What the version describes, for example ``"checkpoint"``.
    source
        Where it came from: a path, or a short description.

    Raises
    ------
    CheckpointError
        If ``found`` is greater than ``supported``.
    """
    if int(found) > int(supported):
        raise CheckpointError(
            f"{source} was written with {what} format version {found}, but this SAEFlow "
            f"supports up to {supported}; upgrade saeflow to read it"
        )
