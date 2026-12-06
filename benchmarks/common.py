"""Shared benchmark scaffolding."""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

import saeflow as sf

__all__ = ["BenchmarkResult", "build_backbone", "measure", "save_results", "system_info"]


@dataclass
class BenchmarkResult:
    """One benchmark measurement.

    Parameters
    ----------
    name
        Benchmark identifier.
    params
        The configuration that was measured.
    rows_per_second
        Activation vectors produced per second.
    trained_rows_per_second
        Activation vectors that reached an optimizer step, per second, summed
        over consumers. This is the headline number: it is what actually
        advances the science.
    seconds
        Measured wall-clock duration, excluding warmup.
    peak_memory_mib
        Peak accelerator memory during the measurement, when available.
    extra
        Any additional numbers worth recording.
    """

    name: str
    params: dict[str, Any]
    rows_per_second: float
    trained_rows_per_second: float
    seconds: float
    peak_memory_mib: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return the result as a plain dict."""
        return asdict(self)


def system_info() -> dict[str, Any]:
    """Describe the machine, so results can be compared meaningfully."""
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "saeflow": sf.__version__,
        "threads": torch.get_num_threads(),
        "cuda": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["device_count"] = torch.cuda.device_count()
        info["device_name"] = torch.cuda.get_device_name(0)
    return info


class _Backbone(nn.Module):
    """A transformer-shaped stand-in with a realistic FLOP profile."""

    def __init__(self, d_model: int, depth: int) -> None:
        super().__init__()
        self.embed = nn.Linear(d_model, d_model)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model)
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(x)
        for layer in self.layers:
            hidden = hidden + layer(hidden)
        return hidden


def build_backbone(
    *, d_model: int = 768, depth: int = 6, device: str = "cpu", dtype: str | None = None
) -> sf.GenericBackbone:
    """Return a benchmark backbone tapped at its middle layer."""
    torch.manual_seed(0)
    model = _Backbone(d_model, depth)
    return sf.GenericBackbone(
        model,
        [sf.HookPoint(name="resid", module=f"layers.{depth // 2}")],
        device=device,
        dtype=dtype,
    )


def measure(
    run: Callable[[], tuple[int, int]],
    *,
    name: str,
    params: Mapping[str, Any],
    warmup: Callable[[], Any] | None = None,
    device: str = "cpu",
) -> BenchmarkResult:
    """Time ``run`` once, after an optional warmup.

    Parameters
    ----------
    run
        Callable returning ``(rows_produced, rows_trained)``.
    name
        Benchmark identifier.
    params
        Configuration recorded alongside the result.
    warmup
        Optional callable run first and discarded.
    device
        Device string, used for memory accounting and synchronisation.

    Returns
    -------
    BenchmarkResult
        The measurement.
    """
    if warmup is not None:
        warmup()
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    produced, trained = run()
    if is_cuda:
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - start, 1e-9)
    return BenchmarkResult(
        name=name,
        params=dict(params),
        rows_per_second=produced / elapsed,
        trained_rows_per_second=trained / elapsed,
        seconds=elapsed,
        peak_memory_mib=(torch.cuda.max_memory_allocated() / 2**20) if is_cuda else 0.0,
    )


def save_results(results: Sequence[BenchmarkResult], path: str | Path) -> Path:
    """Write results plus system information to JSON.

    Parameters
    ----------
    results
        Measurements to record.
    path
        Destination file.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {"system": system_info(), "results": [r.as_dict() for r in results]},
            indent=2,
            sort_keys=True,
        )
    )
    return target
