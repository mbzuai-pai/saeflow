"""Standard-library logging helpers.

SAEFlow logs through the ``saeflow`` logger hierarchy and never configures
handlers on import, so embedding applications keep control of their logging.
"""

from __future__ import annotations

import logging
import os

__all__ = ["configure_logging", "get_logger"]

_ROOT = "saeflow"
_LEVEL_VAR = "SAEFLOW_LOG_LEVEL"


def get_logger(name: str) -> logging.Logger:
    """Return the ``saeflow``-namespaced logger for ``name``.

    Parameters
    ----------
    name
        Usually ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
        A logger under the ``saeflow`` hierarchy.
    """
    if name.startswith(_ROOT):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT}.{name}")


def configure_logging(level: int | str = logging.INFO, *, rank: int = 0) -> None:
    """Attach a single stream handler to the ``saeflow`` logger.

    Intended for scripts and the CLI; libraries embedding SAEFlow should
    configure logging themselves instead.

    Parameters
    ----------
    level
        Logging level for the ``saeflow`` logger. The ``SAEFLOW_LOG_LEVEL``
        environment variable overrides it, and also lifts the quieting of
        non-zero ranks -- when a distributed job hangs, the rank you need to
        hear from is rarely rank 0, and editing code to find out is not an
        option inside a queued job.
    rank
        Distributed rank. Non-zero ranks are quieted to ``WARNING`` so that log
        output is not multiplied by the world size.
    """
    override = os.environ.get(_LEVEL_VAR, "").strip().upper()
    logger = logging.getLogger(_ROOT)
    if override:
        logger.setLevel(override)
    else:
        logger.setLevel(logging.WARNING if rank != 0 else level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        prefix = "" if rank == 0 else f"[rank{rank}] "
        handler.setFormatter(
            logging.Formatter(
                f"%(asctime)s {prefix}%(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"
            )
        )
        logger.addHandler(handler)
    logger.propagate = False
