"""Logging configuration."""

from __future__ import annotations

import logging

from saeflow._internal.logging_utils import configure_logging, get_logger


def test_get_logger_namespaces_under_saeflow():
    assert get_logger("training.trainer").name == "saeflow.training.trainer"
    assert get_logger("saeflow.already").name == "saeflow.already"


def test_non_zero_ranks_are_quieted():
    configure_logging(level=logging.INFO, rank=2)
    assert logging.getLogger("saeflow").level == logging.WARNING
    configure_logging(level=logging.INFO, rank=0)
    assert logging.getLogger("saeflow").level == logging.INFO


def test_the_log_level_env_var_overrides_the_rank_quieting(monkeypatch):
    """A hung distributed job is diagnosed from the rank that is not rank 0.

    Non-zero ranks are quieted so output is not multiplied by the world size,
    but that is exactly backwards when a job wedges: the rank you need to hear
    from is the one that got furthest, and editing code is not an option inside
    a queued job.
    """
    monkeypatch.setenv("SAEFLOW_LOG_LEVEL", "DEBUG")
    configure_logging(rank=3)
    assert logging.getLogger("saeflow").level == logging.DEBUG

    monkeypatch.delenv("SAEFLOW_LOG_LEVEL")
    configure_logging(rank=3)
    assert logging.getLogger("saeflow").level == logging.WARNING
