"""A short soak: the long-run checks, at a length CI can afford."""

from __future__ import annotations

import pytest
from scripts.soak import main as soak_main

pytestmark = pytest.mark.slow


def test_short_soak_is_stable(tmp_path):
    """Sixty seconds of streaming with checkpoint round-trips must stay clean."""
    status = soak_main(
        [
            "--minutes",
            "1.0",
            "--mode",
            "async",
            "--consumers",
            "2",
            "--d-model",
            "64",
            "--data-batch",
            "16",
            "--seq-len",
            "32",
            "--sample-every",
            "50",
            "--checkpoint-every",
            "100",
            # Short runs are dominated by allocator warm-up, so the trend
            # threshold has to be looser than for a multi-hour run.
            "--max-growth-mib-per-hour",
            "4000",
            "--output",
            str(tmp_path / "soak.json"),
        ]
    )
    assert status == 0, (tmp_path / "soak.json").read_text()
