"""Raw-text prompt source for generative backbones."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch

from saeflow._internal.errors import ConfigError
from saeflow.data.sources import BaseDataSource

__all__ = ["PromptSource", "load_prompts", "split_prompts"]

#: Keys a prompt record may use for its text, in the order they are tried.
_TEXT_KEYS = ("prompt", "text", "caption")


def load_prompts(path: str | Path, *, key: str | None = None) -> list[str]:
    """Read prompts from a JSON Lines, JSON, or plain-text file.

    Parameters
    ----------
    path
        File to read. ``.jsonl`` is one JSON object or string per line, ``.json``
        a list, anything else one prompt per line.
    key
        Field holding the text in JSON records. ``None`` tries ``prompt``,
        ``text``, then ``caption``.

    Returns
    -------
    list of str
        The prompts, in file order.
    """
    file = Path(path)
    if not file.exists():
        raise ConfigError(f"prompt file not found: {file}")
    suffix = file.suffix.lower()
    text = file.read_text(encoding="utf-8")
    if suffix == ".jsonl":
        records: list[Any] = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif suffix == ".json":
        records = json.loads(text)
    else:
        return [line for line in text.splitlines() if line.strip()]
    prompts = [_text_of(record, key, file) for record in records]
    if not prompts:
        raise ConfigError(f"prompt file is empty: {file}")
    return prompts


def _text_of(record: Any, key: str | None, file: Path) -> str:
    if isinstance(record, str):
        return record
    if not isinstance(record, dict):
        raise ConfigError(f"{file}: prompt record is {type(record).__name__}, not str or object")
    if key is not None:
        if key not in record:
            raise ConfigError(f"{file}: record has no key {key!r}; keys are {sorted(record)}")
        return str(record[key])
    for candidate in _TEXT_KEYS:
        if candidate in record:
            return str(record[candidate])
    raise ConfigError(
        f"{file}: record has none of {list(_TEXT_KEYS)}; keys are {sorted(record)}. "
        "Set data.kwargs.key to name the text field."
    )


def split_prompts(
    prompts: Sequence[str], *, fractions: Sequence[float], seed: int = 0
) -> list[list[str]]:
    """Partition prompts into disjoint splits, deterministically.

    The shuffle is seeded and the cuts are by index, so the same prompt file and
    seed always give the same splits -- a validation prompt must never have been
    trained on, and that has to survive a restart on another machine.

    Parameters
    ----------
    prompts
        The full prompt list.
    fractions
        Fraction of the whole for each split after the first. The first split
        takes the remainder, so ``[0.05]`` means 95/5 train/validation.
    seed
        Shuffle seed.

    Returns
    -------
    list of list of str
        ``len(fractions) + 1`` splits.

    Examples
    --------
    >>> train, validation = split_prompts([f"p{i}" for i in range(10)], fractions=[0.2])
    >>> len(train), len(validation)
    (8, 2)
    """
    total = sum(fractions)
    if total >= 1.0 or any(f < 0 for f in fractions):
        raise ConfigError(f"fractions must be non-negative and sum below 1, got {list(fractions)}")
    shuffled = list(prompts)
    random.Random(seed).shuffle(shuffled)
    counts = [int(len(shuffled) * f) for f in fractions]
    splits: list[list[str]] = [shuffled[: len(shuffled) - sum(counts)]]
    cursor = len(splits[0])
    for count in counts:
        splits.append(shuffled[cursor : cursor + count])
        cursor += count
    return splits


class PromptSource(BaseDataSource):
    """Stream batches of prompt strings.

    A generative backbone conditions on text but tokenises it itself, inside the
    pipeline, so this source deliberately does no tokenisation -- unlike
    :class:`~saeflow.data.text.TokenizedTextSource`, which packs token windows
    for a language model read directly.

    Parameters
    ----------
    prompts
        The prompts, or a path to a file :func:`load_prompts` can read.
    batch_size
        Prompts per batch. For image generation this is the number of images
        per backbone call, which is what actually bounds memory.
    key
        Batch key the prompts are yielded under. Match the pipeline's own
        argument name -- ``diffusers`` calls it ``prompt``.
    shuffle
        Shuffle once per epoch.
    seed
        Shuffle seed.
    infinite
        Restart at the end rather than stopping. On-the-fly SAE training runs
        for a step budget, not for an epoch.
    text_key
        Field holding the text when ``prompts`` is a path to JSON records.

    Examples
    --------
    >>> source = PromptSource(["a cat", "a dog", "a bird"], batch_size=2, shuffle=False)
    >>> next(iter(source))
    {'prompt': ['a cat', 'a dog'], 'sample_ids': tensor([0, 1])}
    """

    def __init__(
        self,
        prompts: Sequence[str] | str | Path,
        *,
        batch_size: int = 8,
        key: str = "prompt",
        shuffle: bool = True,
        seed: int = 0,
        infinite: bool = True,
        text_key: str | None = None,
    ) -> None:
        super().__init__(batch_size)
        self.prompts = (
            load_prompts(prompts, key=text_key)
            if isinstance(prompts, str | Path)
            else list(prompts)
        )
        if not self.prompts:
            raise ConfigError("PromptSource needs at least one prompt")
        self.key = key
        self.shuffle = shuffle
        self.seed = seed
        self.infinite = infinite

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield ``{key: [str, ...], 'sample_ids': Tensor}`` batches."""
        while True:
            order = list(range(len(self.prompts)))
            if self.shuffle:
                random.Random(self.seed + self._epoch).shuffle(order)
            for start in range(self._position, len(order) - self.batch_size + 1, self.batch_size):
                chunk = order[start : start + self.batch_size]
                self._position = start + self.batch_size
                yield {
                    self.key: [self.prompts[i] for i in chunk],
                    "sample_ids": torch.tensor(chunk, dtype=torch.long),
                }
            self._position = 0
            self._epoch += 1
            if not self.infinite:
                return
