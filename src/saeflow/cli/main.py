"""Command-line interface.

``saeflow`` exposes the same operations the Python API does, so a config file
plus a shell command is enough for cluster work::

    saeflow train configs/pythia_topk.yaml --set runtime.max_steps=20000
    saeflow sweep configs/sweep_k.yaml --index $SLURM_ARRAY_TASK_ID
    saeflow autotune configs/pythia_topk.yaml
    saeflow info
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from saeflow._internal.errors import SAEFlowError
from saeflow._internal.logging_utils import configure_logging, get_logger
from saeflow._version import __version__

_log = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Returns
    -------
    argparse.ArgumentParser
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="saeflow",
        description="Streaming-first, activation-centric sparse autoencoder training.",
    )
    parser.add_argument("--version", action="version", version=f"saeflow {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug-level logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def _common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("config", type=Path, help="path to a YAML or JSON run configuration")
        sub.add_argument(
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="override a config value, e.g. --set saes.0.lr=1e-4 (repeatable)",
        )

    train = subparsers.add_parser("train", help="train from a configuration")
    _common(train)
    train.add_argument("--max-steps", type=int, default=None, help="cap on producer steps")
    train.add_argument(
        "--resume",
        default=None,
        help="'auto', 'never', or an explicit checkpoint directory",
    )
    train.add_argument(
        "--parallel-mode",
        choices=("auto", "replicated", "sharded"),
        default="auto",
        help="distributed layout to plan",
    )

    sweep = subparsers.add_parser("sweep", help="expand and run a sweep")
    _common(sweep)
    sweep.add_argument("--index", type=int, default=None, help="run only this sweep member")
    sweep.add_argument("--dry-run", action="store_true", help="print members without running")
    sweep.add_argument("--max-steps", type=int, default=None, help="cap on producer steps")

    tune = subparsers.add_parser("autotune", help="search execution knobs for throughput")
    _common(tune)
    tune.add_argument(
        "--write",
        type=Path,
        default=None,
        help="write the tuned configuration to this path",
    )

    evaluate = subparsers.add_parser("eval", help="evaluate trained autoencoders")
    _common(evaluate)
    evaluate.add_argument(
        "--checkpoint", type=Path, default=None, help="checkpoint directory (default: latest)"
    )
    evaluate.add_argument("--steps", type=int, default=20, help="producer steps of eval data")

    subparsers.add_parser("info", help="print environment and version information")
    return parser


def _load(args: argparse.Namespace) -> Any:
    from saeflow.config.io import load_config

    config = load_config(args.config, overrides=args.overrides)
    if getattr(args, "resume", None):
        config.checkpoint.resume = args.resume
    return config


def _run_training(config: Any, *, max_steps: int | None, parallel_mode: str = "auto") -> int:
    from saeflow.experiment import Experiment

    with Experiment.from_config(config, parallel_mode=parallel_mode) as experiment:  # type: ignore[arg-type]
        experiment.autotune()
        summary = experiment.fit(max_steps=max_steps)
    failed = [r for reports in summary.reports.values() for r in reports if not r.ok]
    return 1 if failed else 0


def cmd_train(args: argparse.Namespace) -> int:
    """Run ``saeflow train``."""
    return _run_training(_load(args), max_steps=args.max_steps, parallel_mode=args.parallel_mode)


def cmd_sweep(args: argparse.Namespace) -> int:
    """Run ``saeflow sweep``."""
    from saeflow.config.io import apply_overrides
    from saeflow.config.sweep import expand_sweep, load_sweep

    spec = load_sweep(args.config)
    apply_overrides(spec.base, args.overrides)
    members = expand_sweep(spec)

    if args.dry_run:
        for i, member in enumerate(members):
            note = member.notes.strip().splitlines()[-1] if member.notes.strip() else ""
            print(f"[{i:3d}] {member.name}  {note}")
        print(f"{len(members)} member(s)")
        return 0

    selected = members if args.index is None else [members[args.index]]
    status = 0
    for member in selected:
        _log.info("=== sweep member %s ===", member.name)
        status |= _run_training(member, max_steps=args.max_steps)
    return status


def cmd_autotune(args: argparse.Namespace) -> int:
    """Run ``saeflow autotune``."""
    from saeflow.config.io import save_config
    from saeflow.experiment import Experiment

    config = _load(args)
    config.tune.enabled = True
    if not config.tune.search:
        config.tune.search = {
            "data.batch_size": [
                max(1, config.data.batch_size // 2),
                config.data.batch_size,
                config.data.batch_size * 2,
            ],
            "runtime.mode": ["sync", "async"],
            "runtime.queue_depth": [1, 2, 4],
        }
    with Experiment.from_config(config) as experiment:
        result = experiment.autotune()
    if result is None:
        _log.warning("autotune produced no result on this rank")
        return 0
    print(result.summary())
    if args.write:
        save_config(config, args.write)
        print(f"wrote tuned config to {args.write}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Run ``saeflow eval``."""
    from saeflow.evaluation.evaluator import EvaluationSuite, MetricEvaluator
    from saeflow.experiment import Experiment

    config = _load(args)
    config.checkpoint.resume = str(args.checkpoint) if args.checkpoint else "auto"
    config.checkpoint.every = 0
    config.checkpoint.save_at_end = False

    with Experiment.from_config(config) as experiment:
        summary = experiment.fit(max_steps=args.steps)
        results: dict[str, dict[str, float]] = {}
        for trainer in experiment.trainers:
            suite = EvaluationSuite([MetricEvaluator(every=None, at_end=True)])
            reports = suite.run(trainer.eval_context(), final=True)
            results[trainer.name] = {
                key: value for report in reports for key, value in report.metrics.items()
            }
    print(json.dumps({"step": summary.steps, "metrics": results}, indent=2, sort_keys=True))
    return 0


def cmd_info(_args: argparse.Namespace) -> int:
    """Run ``saeflow info``."""
    import platform

    import torch
    from torch.version import cuda

    lines = [
        f"saeflow            {__version__}",
        f"python             {platform.python_version()} ({platform.platform()})",
        f"torch              {torch.__version__}",
        f"cuda available     {torch.cuda.is_available()}",
    ]
    if torch.cuda.is_available():
        lines.append(f"cuda version       {cuda}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            lines.append(
                f"  device {i}         {props.name} ({props.total_memory / 2**30:.1f} GiB)"
            )
    if torch.backends.mps.is_available():
        lines.append("mps available      True")
    for extra in ("transformers", "datasets", "diffusers", "wandb"):
        try:
            module = __import__(extra)
            lines.append(f"{extra:<18} {getattr(module, '__version__', 'installed')}")
        except ImportError:
            lines.append(f"{extra:<18} not installed")
    print("\n".join(lines))
    return 0


_COMMANDS = {
    "train": cmd_train,
    "sweep": cmd_sweep,
    "autotune": cmd_autotune,
    "eval": cmd_eval,
    "info": cmd_info,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``saeflow`` console script.

    Parameters
    ----------
    argv
        Argument list. ``None`` reads :data:`sys.argv`.

    Returns
    -------
    int
        Process exit status.
    """
    import logging

    args = build_parser().parse_args(argv)
    configure_logging(logging.DEBUG if args.verbose else logging.INFO)
    try:
        return _COMMANDS[args.command](args)
    except SAEFlowError as exc:
        _log.error("%s: %s", type(exc).__name__, exc)
        return 2
    except KeyboardInterrupt:  # pragma: no cover - interactive
        _log.warning("interrupted")
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
