"""Forward-hook management for arbitrary PyTorch backbones."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from saeflow._internal.errors import HookError
from saeflow._internal.logging_utils import get_logger
from saeflow.activation.batch import HookPoint

__all__ = ["HookManager", "extract_tensor", "inject_tensor", "resolve_module"]

_log = get_logger(__name__)


def resolve_module(root: nn.Module, path: str) -> nn.Module:
    """Resolve a dotted module path against a root module.

    Parameters
    ----------
    root
        The module to resolve against.
    path
        A dotted attribute path such as ``"model.layers.12.mlp"``. Numeric
        components index into ``nn.Sequential`` / ``nn.ModuleList``. An empty
        path returns ``root``.

    Returns
    -------
    torch.nn.Module
        The resolved submodule.

    Raises
    ------
    HookError
        If the path does not resolve to a module.
    """
    if not path:
        return root
    current: Any = root
    for part in path.split("."):
        if part.isdigit() and isinstance(current, nn.Module | Sequence):
            try:
                current = current[int(part)]  # type: ignore[index]
                continue
            except (IndexError, KeyError, TypeError) as exc:
                raise HookError(f"cannot index {part!r} while resolving {path!r}") from exc
        if not hasattr(current, part):
            available = (
                [n for n, _ in current.named_children()] if isinstance(current, nn.Module) else []
            )
            raise HookError(
                f"module path {path!r} is invalid at {part!r}; available children: {available}"
            )
        current = getattr(current, part)
    if not isinstance(current, nn.Module):
        raise HookError(f"module path {path!r} resolved to {type(current).__name__}, not a Module")
    return current


def extract_tensor(value: Any, hook: HookPoint) -> Tensor:
    """Pull the tensor named by ``hook`` out of a raw hook payload.

    Parameters
    ----------
    value
        Whatever the module returned (or received, for input hooks).
    hook
        The tap describing which part of that payload to keep.

    Returns
    -------
    torch.Tensor
        The selected tensor.

    Raises
    ------
    HookError
        If the payload cannot be reduced to a tensor by this hook's rules.
    """
    if hook.key is not None:
        if not isinstance(value, Mapping):
            raise HookError(
                f"hook {hook.name!r} specifies key={hook.key!r} but the captured value is "
                f"{type(value).__name__}, not a mapping"
            )
        value = value[hook.key]
    elif isinstance(value, tuple | list):
        if hook.index is None:
            if len(value) != 1:
                raise HookError(
                    f"hook {hook.name!r} captured a {type(value).__name__} of length "
                    f"{len(value)}; set HookPoint(index=...) to disambiguate"
                )
            value = value[0]
        else:
            value = value[hook.index]
    elif hook.index is not None and not isinstance(value, Tensor):
        raise HookError(
            f"hook {hook.name!r} specifies index={hook.index} but the captured value is a "
            f"{type(value).__name__}, which cannot be indexed"
        )
    if not isinstance(value, Tensor):
        raise HookError(
            f"hook {hook.name!r} captured {type(value).__name__}, expected a Tensor. "
            "Use HookPoint(index=...) or HookPoint(key=...) to select a tensor."
        )
    return value


def _delta(inputs: Any, output: Any, hook: HookPoint) -> Tensor:
    """Return output minus input, the update a residual block contributes.

    Promoted to float32 before subtracting: in bf16 the difference of two nearby
    activations is mostly cancellation, and the block update is exactly the small
    quantity being cancelled out.
    """
    incoming = extract_tensor(inputs, replace(hook, index=hook.input_index or 0))
    outgoing = extract_tensor(output, hook)
    if incoming.shape != outgoing.shape:
        raise HookError(
            f"hook {hook.name!r} uses site='delta' but the module's input "
            f"{tuple(incoming.shape)} and output {tuple(outgoing.shape)} differ in shape, "
            "so there is no update to subtract. Set input_index to pick the residual "
            "stream out of the inputs tuple."
        )
    return outgoing.float() - incoming.float()


def _reduce(hook: HookPoint, fires: list[Tensor]) -> Tensor:
    """Collapse one hook's firings into the single tensor the batch is built from."""
    if len(fires) == 1:
        return fires[0]
    if hook.reduce is None:
        raise HookError(
            f"hook {hook.name!r} fired {len(fires)} times in one capture but declares no "
            "reduce policy, so all but one activation would be discarded. This is what a "
            "sampling loop looks like. Set HookPoint(reduce='concat') to keep every "
            "firing, or reduce='last' to keep only the final one."
        )
    if hook.reduce == "last":
        return fires[-1]
    return torch.cat(fires, dim=0)


def inject_tensor(value: Any, hook: HookPoint, replacement: Tensor) -> Any:
    """Rebuild a hook payload with ``replacement`` substituted in.

    The inverse of :func:`extract_tensor`: a module that returned a tuple gets a
    tuple back, so downstream code cannot tell an intervention happened.

    Parameters
    ----------
    value
        The original payload.
    hook
        The tap describing which part of the payload to replace.
    replacement
        The tensor to substitute.

    Returns
    -------
    object
        A payload of the same shape as ``value``.
    """
    if hook.key is not None:
        updated = dict(value)
        updated[hook.key] = replacement
        return updated
    if isinstance(value, tuple | list):
        items = list(value)
        items[hook.index or 0] = replacement
        return tuple(items) if isinstance(value, tuple) else items
    return replacement


class HookManager:
    """Register forward hooks and collect their activations.

    The manager is stateless between captures: :meth:`capture` clears the
    buffer on entry, so a manager can be reused across forward passes.

    Parameters
    ----------
    module
        The root module hooks are resolved against.
    hook_points
        The taps to install.
    detach
        Detach captured tensors from the autograd graph (default ``True``).
        SAE training never backpropagates into the backbone, and detaching
        keeps the backbone graph from being retained.

    Examples
    --------
    >>> import torch
    >>> from torch import nn
    >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))
    >>> manager = HookManager(model, [HookPoint(name="mid", module="1")])
    >>> with manager.capture() as captured:
    ...     _ = model(torch.zeros(2, 4))
    >>> tuple(captured["mid"].shape)
    (2, 8)
    """

    def __init__(
        self,
        module: nn.Module,
        hook_points: Sequence[HookPoint],
        *,
        detach: bool = True,
    ) -> None:
        if not hook_points:
            raise HookError("HookManager requires at least one HookPoint")
        names = [h.name for h in hook_points]
        duplicates = {n for n in names if names.count(n) > 1}
        if duplicates:
            raise HookError(f"duplicate hook names: {sorted(duplicates)}")

        self._module = module
        self._hook_points = list(hook_points)
        self._detach = detach
        self._buffer: dict[str, Tensor] = {}
        self._fires: dict[str, list[Tensor]] = {h.name: [] for h in hook_points}
        self._handles: list[RemovableHandle] = []
        # capture() installs hooks, runs a forward, and reads a shared buffer.
        # Two threads doing that at once -- the async producer and an evaluator
        # that needs the backbone, which is the documented way to write one --
        # interleave into three distinct failures: the second attach is a no-op
        # because handles already exist, the first remove strips the hooks out
        # from under the second forward, and whichever forward finishes last
        # overwrites the buffer the other is about to read. Serialise it.
        self._lock = threading.RLock()
        # Fail fast on bad paths rather than silently capturing nothing.
        for hook in self._hook_points:
            resolve_module(module, hook.module)

    @property
    def hook_points(self) -> tuple[HookPoint, ...]:
        """The installed hook points."""
        return tuple(self._hook_points)

    @property
    def hook_names(self) -> tuple[str, ...]:
        """Names of the installed hook points."""
        return tuple(h.name for h in self._hook_points)

    def _make_hook(self, hook: HookPoint) -> Any:
        def _forward_hook(_module: nn.Module, inputs: Any, output: Any) -> None:
            if hook.site == "delta":
                tensor = _delta(inputs, output, hook)
            else:
                tensor = extract_tensor(inputs if hook.site == "input" else output, hook)
            self._fires[hook.name].append(tensor.detach() if self._detach else tensor)

        return _forward_hook

    def attach(self) -> None:
        """Install the forward hooks. Idempotent."""
        if self._handles:
            return
        for hook in self._hook_points:
            target = resolve_module(self._module, hook.module)
            self._handles.append(target.register_forward_hook(self._make_hook(hook)))
        _log.debug("attached %d hook(s): %s", len(self._handles), list(self.hook_names))

    def remove(self) -> None:
        """Remove the forward hooks. Idempotent."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @contextmanager
    def capture(self) -> Iterator[dict[str, Tensor]]:
        """Context manager yielding the dict that hooks write into.

        The dict is cleared on entry and populated during the forward pass that
        happens inside the ``with`` block. It is validated on exit: a hook that
        never fired raises :class:`~saeflow._internal.errors.HookError` rather
        than silently yielding fewer activations than requested.

        Held under a reentrant lock, so concurrent captures of the same backbone
        queue rather than corrupting each other. Re-entering on the same thread
        is fine; that is what an intervention does.

        Yields
        ------
        dict of str to torch.Tensor
            Hook name to captured tensor.

        Raises
        ------
        HookError
            If any hook point did not fire during the block.
        """
        with self._lock:
            self._buffer.clear()
            for fires in self._fires.values():
                fires.clear()
            self.attach()
            try:
                yield self._buffer
            finally:
                self.remove()
            missing = [name for name in self.hook_names if not self._fires[name]]
            if not missing:
                for hook in self._hook_points:
                    self._buffer[hook.name] = _reduce(hook, self._fires[hook.name])
                    self._fires[hook.name].clear()
        if missing:
            raise HookError(
                f"hook(s) {missing} never fired during the forward pass; the module may be "
                "unused for this input, or wrapped by a compiled/traced graph"
            )

    def __enter__(self) -> HookManager:
        self.attach()
        return self

    def __exit__(self, *exc: object) -> None:
        self.remove()

    def __del__(self) -> None:
        # Hooks keep the module alive; drop them if the manager is collected.
        # Runs during interpreter teardown too, where imports may already be
        # torn down -- never let it raise.
        with contextlib.suppress(Exception):  # pragma: no cover - teardown only
            self.remove()

    def __repr__(self) -> str:
        return f"HookManager(hooks={list(self.hook_names)}, attached={bool(self._handles)})"
