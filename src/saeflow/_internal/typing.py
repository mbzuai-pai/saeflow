"""Shared type aliases used across the package."""

from __future__ import annotations

from typing import TypeAlias

import torch

__all__ = [
    "DTypeLike",
    "DeviceLike",
]

DeviceLike: TypeAlias = "str | torch.device"
DTypeLike: TypeAlias = "str | torch.dtype"
