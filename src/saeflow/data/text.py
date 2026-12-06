"""Tokenised text sources for language-model backbones."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor

from saeflow._internal.errors import ConfigError
from saeflow._internal.logging_utils import get_logger
from saeflow.data.sources import BaseDataSource

__all__ = ["TokenizedTextSource"]

_log = get_logger(__name__)


class TokenizedTextSource(BaseDataSource):
    """Stream fixed-length token windows from a Hugging Face dataset.

    Documents are tokenised and concatenated into a single stream, then cut
    into ``seq_len`` windows. Packing this way keeps every position a real
    token: padding-heavy batches waste backbone compute, which is the scarce
    resource in on-the-fly SAE training.

    Parameters
    ----------
    dataset
        Hub dataset id, or an already-loaded dataset object.
    tokenizer
        Tokenizer name, or an already-loaded tokenizer.
    batch_size
        Sequences per batch.
    seq_len
        Tokens per sequence.
    split
        Dataset split.
    text_column
        Column holding the raw text.
    streaming
        Stream the dataset instead of downloading it. Necessary for corpora
        that do not fit on local disk.
    add_bos
        Prepend the tokenizer's BOS token to each window.
    seed
        Shuffle seed for the underlying dataset.
    buffer_documents
        Documents tokenised per refill of the packing buffer.
    trust_remote_code
        Forwarded to ``datasets.load_dataset``.

    Raises
    ------
    ConfigError
        If ``transformers``/``datasets`` are not installed.

    Notes
    -----
    Streaming datasets cannot be replayed cheaply, so checkpoint resume
    fast-forwards by re-reading from the start. For long runs prefer a
    non-streaming dataset, or accept that resume re-tokenises the prefix.
    """

    def __init__(
        self,
        dataset: str | Any,
        tokenizer: str | Any,
        *,
        batch_size: int = 8,
        seq_len: int = 128,
        split: str = "train",
        text_column: str = "text",
        streaming: bool = True,
        add_bos: bool = True,
        seed: int = 0,
        buffer_documents: int = 64,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__(batch_size)
        try:
            from datasets import load_dataset
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ConfigError(
                "TokenizedTextSource requires the 'transformers' extra: "
                "pip install 'saeflow[transformers]'"
            ) from exc

        self.tokenizer = (
            AutoTokenizer.from_pretrained(tokenizer) if isinstance(tokenizer, str) else tokenizer
        )
        self.dataset = (
            load_dataset(
                dataset, split=split, streaming=streaming, trust_remote_code=trust_remote_code
            )
            if isinstance(dataset, str)
            else dataset
        )
        self.seq_len = seq_len
        self.text_column = text_column
        self.streaming = streaming
        self.add_bos = add_bos and self.tokenizer.bos_token_id is not None
        self.seed = seed
        self.buffer_documents = max(1, buffer_documents)
        self._sample_counter = 0

    def _documents(self) -> Iterator[str]:
        source = self.dataset
        if hasattr(source, "shuffle"):
            try:
                source = source.shuffle(seed=self.seed)
            except (TypeError, ValueError):  # pragma: no cover - dataset dependent
                _log.debug("dataset does not support shuffle(seed=...); using natural order")
        while True:
            for record in source:
                text = record.get(self.text_column) if isinstance(record, dict) else None
                if text:
                    yield text

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        """Yield packed ``{"input_ids", "attention_mask", "sample_ids"}`` batches."""
        window = self.seq_len - (1 if self.add_bos else 0)
        stream: list[int] = []
        pending: list[list[int]] = []
        documents = self._documents()
        skip_batches = self._position // self.batch_size

        emitted = 0
        while True:
            while len(pending) < self.batch_size:
                if len(stream) < window:
                    texts = [next(documents) for _ in range(self.buffer_documents)]
                    # verbose=False silences the tokenizer's "sequence longer
                    # than the model's maximum length" warning. Here it is
                    # wrong: whole documents are tokenised on purpose and then
                    # cut into `window`-sized chunks below, so nothing longer
                    # than a window ever reaches the model. Left on, the warning
                    # fires for every long document and claims indexing errors
                    # that cannot happen.
                    encoded = self.tokenizer(texts, add_special_tokens=False, verbose=False)[
                        "input_ids"
                    ]
                    eos = self.tokenizer.eos_token_id
                    for ids in encoded:
                        stream.extend(ids)
                        if eos is not None:
                            stream.append(eos)
                    continue
                chunk = stream[:window]
                stream = stream[window:]
                if self.add_bos:
                    chunk = [self.tokenizer.bos_token_id, *chunk]
                pending.append(chunk)

            batch_ids = pending[: self.batch_size]
            pending = pending[self.batch_size :]
            emitted += 1
            if emitted <= skip_batches:
                self._sample_counter += self.batch_size
                continue

            input_ids = torch.tensor(batch_ids, dtype=torch.long)
            sample_ids = torch.arange(
                self._sample_counter, self._sample_counter + input_ids.shape[0], dtype=torch.long
            )
            self._sample_counter += input_ids.shape[0]
            self._position += self.batch_size
            yield {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
                "sample_ids": sample_ids,
            }
