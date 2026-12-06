"""Device and dtype resolution helpers."""

from __future__ import annotations

import torch

from saeflow._internal.errors import ConfigError
from saeflow._internal.typing import DeviceLike, DTypeLike

__all__ = [
    "accumulator_dtype",
    "default_device",
    "resolve_device",
    "resolve_dtype",
    "resolve_optional_device",
]

_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "float": torch.float32,
    "float64": torch.float64,
    "double": torch.float64,
}


def default_device() -> torch.device:
    """Return the best available device.

    Returns
    -------
    torch.device
        ``cuda`` when a CUDA/ROCm device is visible, otherwise ``mps`` on Apple
        silicon, otherwise ``cpu``.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_device(device: DeviceLike | None) -> torch.device:
    """Normalise a device specification to a :class:`torch.device`.

    Parameters
    ----------
    device
        A device string, a :class:`torch.device`, ``"auto"``, or ``None``.
        ``None`` and ``"auto"`` both select :func:`default_device`.

    Returns
    -------
    torch.device
        The resolved device.
    """
    if device is None or device == "auto":
        return default_device()
    return torch.device(device)


def resolve_optional_device(device: DeviceLike | None) -> torch.device | None:
    """Resolve a device spec, keeping ``None`` as "leave tensors where they are".

    :func:`resolve_device` maps both ``None`` and ``"auto"`` onto the local
    accelerator, which is right for a component that must place something and
    wrong for one that only moves data if asked. Those components were each
    calling ``torch.device(device)`` directly instead, which raises on
    ``"auto"`` -- the spelling the configuration schema documents and defaults
    to.

    Parameters
    ----------
    device
        A device string, a :class:`torch.device`, ``"auto"``, or ``None``.

    Returns
    -------
    torch.device or None
        ``None`` for ``None``; the local accelerator for ``"auto"``; otherwise
        the named device.
    """
    return None if device is None else resolve_device(device)


def resolve_dtype(dtype: DTypeLike | None, default: torch.dtype = torch.float32) -> torch.dtype:
    """Normalise a dtype specification to a :class:`torch.dtype`.

    Parameters
    ----------
    dtype
        A dtype name such as ``"bfloat16"``, a :class:`torch.dtype`, or ``None``.
    default
        Returned when ``dtype`` is ``None``.

    Returns
    -------
    torch.dtype
        The resolved dtype.

    Raises
    ------
    ConfigError
        If ``dtype`` is a string that does not name a supported dtype.
    """
    if dtype is None:
        return default
    if isinstance(dtype, torch.dtype):
        return dtype
    key = dtype.replace("torch.", "").strip().lower()
    if key not in _DTYPES:
        raise ConfigError(f"unknown dtype {dtype!r}; expected one of {sorted(_DTYPES)}")
    return _DTYPES[key]


def accumulator_dtype(device: torch.device | str | None) -> torch.dtype:
    """Return the widest float dtype the device supports for accumulation.

    Activation sums run over billions of rows, so they accumulate in float64
    wherever that exists. Apple's MPS backend has no float64 at all -- it
    raises rather than downcasting -- so those runs accumulate in float32 and
    lose a little precision in the long-run feature statistics. Nothing in
    training depends on that precision; only the reported moments do.

    Parameters
    ----------
    device
        The device the buffers will live on.

    Returns
    -------
    torch.dtype
        ``torch.float64``, or ``torch.float32`` on MPS.
    """
    if device is None:
        return torch.float64
    return torch.float32 if torch.device(device).type == "mps" else torch.float64
