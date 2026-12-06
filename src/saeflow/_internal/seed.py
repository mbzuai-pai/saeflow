"""Deterministic seeding and RNG state capture.

Reproducing an interrupted run bit-for-bit requires restoring every random
number generator that participates in training, not just PyTorch's. These
helpers snapshot and restore the full set.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

__all__ = ["get_rng_state", "seed_everything", "set_rng_state"]


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs.

    Parameters
    ----------
    seed
        The base seed.
    deterministic
        When ``True``, also request deterministic cuDNN/cuBLAS kernels. This
        can slow training down noticeably and is intended for regression tests.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_rng_state() -> dict[str, Any]:
    """Capture the state of every RNG SAEFlow touches.

    Returns
    -------
    dict
        A picklable snapshot suitable for embedding in a checkpoint.
    """
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG state captured by :func:`get_rng_state`.

    Parameters
    ----------
    state
        A snapshot produced by :func:`get_rng_state`. Missing keys are skipped,
        so a checkpoint written on a CUDA host can be resumed on CPU.
    """
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(torch.as_tensor(state["torch"], dtype=torch.uint8))
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([torch.as_tensor(s, dtype=torch.uint8) for s in state["cuda"]])
