"""Check every model in ``TESTED_MODELS`` against the running library.

The table in :mod:`saeflow.backbone.tested` claims a family, an adapter, hook
names, and a width for each model. Those claims decay: a ``transformers`` release
renames a stack, a Hub repo changes its architecture string, an adapter default
moves. This script loads each model for real, taps it, and compares.

    python scripts/verify_zoo.py                    # every entry
    python scripts/verify_zoo.py --family pipeline  # one family
    python scripts/verify_zoo.py --model gpt2       # one model
    python scripts/verify_zoo.py --update           # rewrite the table's widths

Needs network and, for the pipelines, a GPU. Nothing in the test suite depends
on it: this is the tool that keeps a hand-maintained table honest.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any

import torch

import saeflow as sf
from saeflow.backbone.tested import TESTED_MODELS, TestedModel


def _batch(entry: TestedModel, backbone: Any) -> Any:
    """Build the smallest batch that will drive this family's forward."""
    if entry.family == "pipeline":
        return {"prompt": ["a photo of a cat"]}
    if entry.family == "vision_encoder":
        size = getattr(getattr(backbone.model, "config", None), "image_size", 224)
        return {"pixel_values": torch.randn(1, 3, size, size)}
    if entry.family == "audio_encoder":
        return {"input_values": torch.randn(1, 16_000)}
    return {"input_ids": torch.randint(0, 1000, (1, 16))}


def _build(entry: TestedModel, device: str) -> Any:
    """Construct the adapter the table claims, the way a user would."""
    if entry.family == "pipeline":
        from diffusers import DiffusionPipeline

        pipeline = DiffusionPipeline.from_pretrained(entry.model, torch_dtype=torch.bfloat16)
        return sf.backbone_for(
            pipeline,
            layers=[entry.layer],
            device=device,
            reduce="concat",
            call_kwargs=dict(entry.call_kwargs),
        )
    return sf.backbone_for(entry.model, layers=[entry.layer], device=device)


def verify(entry: TestedModel, device: str) -> dict[str, Any]:
    """Load, tap, and run one model; return what was actually observed."""
    backbone = _build(entry, device)
    report = sf.describe_model(backbone.pipeline if entry.family == "pipeline" else entry.model)
    with torch.no_grad():
        captured = backbone(_batch(entry, backbone))
    (name, batch), *_ = captured.items()
    return {
        "family": report.family,
        "adapter": type(backbone).__name__,
        "hook": name,
        "d_model": int(batch.values.shape[-1]),
        "shape": tuple(batch.values.shape),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", help="verify only this family")
    parser.add_argument("--model", help="verify only this model id")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--update", action="store_true", help="print corrected table rows")
    args = parser.parse_args()

    entries = [
        e
        for e in TESTED_MODELS
        if (args.family is None or e.family == args.family)
        and (args.model is None or args.model in e.model)
    ]
    if not entries:
        print("no entries matched", file=sys.stderr)
        return 2

    failures, corrections = 0, []
    for entry in entries:
        print(f"\n=== {entry.model}  ({entry.family})")
        try:
            got = verify(entry, args.device)
        except Exception:
            failures += 1
            print(
                "  FAILED\n" + "".join(f"  {ln}" for ln in traceback.format_exc().splitlines(True))
            )
            continue
        claims = {"family": entry.family, "hook": entry.hook, "d_model": entry.d_model}
        wrong = {k: (v, got[k]) for k, v in claims.items() if got[k] != v}
        print(f"  adapter {got['adapter']}  hook {got['hook']}  d_model {got['d_model']}")
        print(f"  captured {got['shape']}")
        if wrong:
            failures += 1
            for key, (claimed, actual) in wrong.items():
                print(f"  MISMATCH {key}: table says {claimed!r}, reality is {actual!r}")
            corrections.append({**entry.as_dict(), **{k: got[k] for k in wrong}})
        else:
            print("  matches the table")

    print(f"\n{len(entries) - failures}/{len(entries)} entries verified on {args.device}")
    if args.update and corrections:
        print("\ncorrected rows:\n" + json.dumps(corrections, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
