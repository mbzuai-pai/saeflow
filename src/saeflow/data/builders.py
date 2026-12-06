"""Build data sources from configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from saeflow._internal.errors import ConfigError
from saeflow.config.schema import DataConfig
from saeflow.data.sources import DataSource, TensorDataSource

__all__ = ["build_data_source"]


def build_data_source(config: DataConfig, *, data: Any | None = None) -> DataSource:
    """Construct the data source described by ``config``.

    Parameters
    ----------
    config
        The data section of a run configuration.
    data
        An already-built source or tensor payload supplied from Python, which
        takes precedence over ``config.type``.

    Returns
    -------
    DataSource
        The constructed source.

    Raises
    ------
    ConfigError
        If the type is unknown or required arguments are missing.
    """
    if data is not None:
        if isinstance(data, DataSource):
            return data
        return TensorDataSource(
            data,
            batch_size=config.batch_size,
            shuffle=config.shuffle,
            seed=config.seed,
            infinite=config.infinite,
        )

    kind = config.type.lower()
    kwargs = dict(config.kwargs)

    if kind in ("tensor", "random", "synthetic"):
        if "path" in kwargs:
            payload = torch.load(Path(kwargs.pop("path")), map_location="cpu", weights_only=False)
            key = kwargs.pop("key", None)
            tensors = payload[key] if key else payload
        else:
            num_samples = int(kwargs.pop("num_samples", 4096))
            shape = tuple(kwargs.pop("shape", (64,)))
            generator = torch.Generator().manual_seed(config.seed)
            tensors = torch.randn(num_samples, *shape, generator=generator)
        return TensorDataSource(
            tensors,
            batch_size=config.batch_size,
            shuffle=config.shuffle,
            seed=config.seed,
            infinite=config.infinite,
            **kwargs,
        )

    if kind in ("prompt", "prompts"):
        from saeflow.data.prompts import PromptSource

        prompts = kwargs.pop("prompts", None) or kwargs.pop("path", None)
        if prompts is None:
            raise ConfigError(
                "data.type='prompt' needs kwargs 'path' (a .jsonl/.json/.txt file) "
                "or 'prompts' (an inline list)"
            )
        return PromptSource(
            prompts,
            batch_size=config.batch_size,
            shuffle=config.shuffle,
            seed=config.seed,
            infinite=config.infinite,
            **kwargs,
        )

    if kind in ("text", "hf_text", "tokenized_text"):
        from saeflow.data.text import TokenizedTextSource

        dataset = kwargs.pop("dataset", None)
        tokenizer = kwargs.pop("tokenizer", None)
        if dataset is None or tokenizer is None:
            raise ConfigError(
                "data.type='text' needs kwargs 'dataset' and 'tokenizer' "
                "(for example dataset: monology/pile-uncopyrighted, "
                "tokenizer: EleutherAI/pythia-70m)"
            )
        return TokenizedTextSource(
            dataset,
            tokenizer,
            batch_size=config.batch_size,
            seed=config.seed,
            **kwargs,
        )

    raise ConfigError(
        f"unknown data type {config.type!r}; built-in types are 'tensor', 'random', and 'text'. "
        "Pass a DataSource object to Experiment(...) for anything else."
    )
