"""Locating a model's stack of repeated blocks.

Every transformer SAEFlow taps -- language model, encoder, diffusion
transformer -- is a stack of near-identical blocks under some attribute path,
and the only thing that differs between families is which paths to try. Sharing
the search means the ambiguity handling is shared too: a model with more than
one candidate stack says so rather than picking one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from torch import nn

from saeflow._internal.errors import ConfigError, HookError
from saeflow._internal.logging_utils import get_logger
from saeflow.activation.batch import HookPoint

__all__ = ["block_hook_points", "find_stack", "find_stacks"]

_log = get_logger(__name__)


def find_stacks(model: nn.Module, paths: tuple[str, ...]) -> dict[str, nn.ModuleList]:
    """Return every non-empty ``nn.ModuleList`` among ``paths``, keyed by path.

    Parameters
    ----------
    model
        The model to inspect.
    paths
        Dotted attribute paths to try, in search order.

    Returns
    -------
    dict of str to torch.nn.ModuleList
        All candidates found, in the order they were searched.
    """
    found: dict[str, nn.ModuleList] = {}
    for path in paths:
        current: Any = model
        for part in path.split("."):
            current = getattr(current, part, None)
            if current is None:
                break
        if isinstance(current, nn.ModuleList) and len(current) > 0:
            found[path] = current
    return found


def find_stack(
    model: nn.Module,
    paths: tuple[str, ...],
    *,
    stack: str | None = None,
    kind: str = "layer",
) -> str:
    """Return the one stack to tap, or say why the choice is not obvious.

    Parameters
    ----------
    model
        The model to inspect.
    paths
        Dotted attribute paths to try, in search order.
    stack
        Substring selecting among several candidates, for example ``"decoder"``
        on an encoder-decoder model.
    kind
        The noun to use in messages: ``"layer"`` or ``"block"``.

    Returns
    -------
    str
        Dotted path to the chosen ``nn.ModuleList``.

    Raises
    ------
    HookError
        If nothing is found, or if ``stack`` matches none or several.

    Notes
    -----
    Picking silently is the hazard this exists to avoid. An encoder-decoder
    model has two stacks, so ``layers=[-1]`` can hand you the last *encoder*
    layer while you believe you asked for the decoder; a Flux-style diffusion
    transformer has both ``transformer_blocks`` and ``single_transformer_blocks``.
    When more than one candidate exists and ``stack`` is not given, this warns
    and names the alternatives.
    """
    candidates = find_stacks(model, paths)
    if not candidates:
        raise HookError(
            f"could not locate the transformer {kind} list on {type(model).__name__}; "
            "pass explicit HookPoint objects with the module paths you want"
        )
    if stack is not None:
        matches = [path for path in candidates if stack in path]
        if not matches:
            raise HookError(
                f"stack={stack!r} matches none of the {kind} stacks on "
                f"{type(model).__name__}: {list(candidates)}"
            )
        if len(matches) > 1:
            raise HookError(
                f"stack={stack!r} is ambiguous on {type(model).__name__}: {matches}. "
                "Use a longer substring, or pass explicit HookPoint objects."
            )
        return matches[0]
    chosen = next(iter(candidates))
    if len(candidates) > 1:
        _log.warning(
            "%s has %d %s stacks %s; tapping %r. Pass stack=... with any distinguishing "
            "substring to choose deliberately -- the default is not necessarily the half "
            "you mean.",
            type(model).__name__,
            len(candidates),
            kind,
            list(candidates),
            chosen,
        )
    return chosen


def _resolve_stack(model: nn.Module, path: str) -> Any:
    """Walk a dotted path down from ``model`` and return what is there."""
    node: Any = model
    for part in path.split("."):
        node = getattr(node, part)
    return node


def block_hook_points(
    model: nn.Module,
    blocks: Sequence[int],
    *,
    stack_path: str,
    prefix: str,
    **fields: Any,
) -> list[HookPoint]:
    """Name one hook point per requested block of a transformer stack.

    Negative indices count from the end, so ``blocks=[-1]`` is the last block
    without the caller needing to know the depth.

    Parameters
    ----------
    model
        The model owning the stack.
    blocks
        Block indices, possibly negative.
    stack_path
        Dotted path to the ``ModuleList``, from :func:`find_stack`.
    prefix
        Hook-name prefix; the index is appended.
    **fields
        Extra :class:`~saeflow.activation.batch.HookPoint` fields -- ``site``,
        ``reduce`` -- applied to every hook.

    Returns
    -------
    list of HookPoint
        One per requested block, in the order requested.

    Raises
    ------
    ConfigError
        If a block index is out of range for the stack's depth.
    """
    depth = len(_resolve_stack(model, stack_path))
    hooks: list[HookPoint] = []
    for raw in blocks:
        index = raw + depth if raw < 0 else raw
        if not 0 <= index < depth:
            raise ConfigError(f"block {raw} is out of range for a model with {depth} blocks")
        hooks.append(HookPoint(name=f"{prefix}_{index}", module=f"{stack_path}.{index}", **fields))
    _log.info("tapping %s at %s", stack_path, [hook.name for hook in hooks])
    return hooks
