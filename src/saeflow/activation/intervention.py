"""Replacing activations mid-forward.

Reading activations answers *what a model represents*. Replacing them answers
*what the model does with that representation* -- which is the question behind
loss-recovered scores, ablation studies, and feature steering. The mechanism is
the same forward hook, used for its return value instead of its side effect.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from saeflow._internal.errors import ConfigError
from saeflow.activation.batch import HookPoint
from saeflow.activation.hooks import extract_tensor, inject_tensor, resolve_module

__all__ = ["InterventionManager", "mean_ablate", "zero_ablate"]

#: An edit maps the captured activation to its replacement.
Edit = Callable[[Tensor], Tensor]


def zero_ablate(activation: Tensor) -> Tensor:
    """Replace an activation with zeros.

    The crudest ablation, and often too crude: zero is far outside the
    activation distribution, so the damage it does overstates the component's
    importance. Prefer :func:`mean_ablate` for attribution.
    """
    return activation.new_zeros(activation.shape)


def mean_ablate(activation: Tensor) -> Tensor:
    """Replace an activation with its batch mean, keeping the distribution's scale.

    The standard baseline for "what if this component carried no
    input-dependent information", used as the denominator of loss-recovered
    scores.
    """
    return activation.mean(dim=0, keepdim=True).expand_as(activation).contiguous()


class InterventionManager:
    """Substitute activations at chosen hook points during a forward pass.

    Parameters
    ----------
    module
        The root module the hook paths resolve against.
    hook_points
        The taps available for intervention.

    Examples
    --------
    >>> import torch
    >>> from torch import nn
    >>> model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))
    >>> manager = InterventionManager(model, [HookPoint(name="mid", module="1")])
    >>> with manager.apply({"mid": zero_ablate}):
    ...     out = model(torch.ones(2, 4))
    >>> bool((out == model[2].bias).all())
    True
    """

    def __init__(self, module: nn.Module, hook_points: Sequence[HookPoint]) -> None:
        self._module = module
        self._hooks = {h.name: h for h in hook_points}
        if not self._hooks:
            raise ConfigError("InterventionManager requires at least one hook point")
        for hook in self._hooks.values():
            resolve_module(module, hook.module)

    @property
    def hook_names(self) -> tuple[str, ...]:
        """Names of the taps available for intervention."""
        return tuple(self._hooks)

    @contextmanager
    def apply(self, edits: Mapping[str, Edit]) -> Iterator[None]:
        """Install ``edits`` for the duration of the block.

        Parameters
        ----------
        edits
            Hook name to a callable mapping the captured activation to its
            replacement. Names not present are left untouched.

        Yields
        ------
        None

        Raises
        ------
        ConfigError
            If an edit names a hook this manager does not know.
        """
        unknown = set(edits) - set(self._hooks)
        if unknown:
            raise ConfigError(
                f"cannot intervene on unknown hook(s) {sorted(unknown)}; "
                f"this manager knows {list(self._hooks)}"
            )
        handles: list[RemovableHandle] = []
        try:
            for name, edit in edits.items():
                hook = self._hooks[name]
                target = resolve_module(self._module, hook.module)
                handles.append(target.register_forward_hook(self._make(hook, edit)))
            yield
        finally:
            for handle in handles:
                handle.remove()

    @staticmethod
    def _make(hook: HookPoint, edit: Edit) -> Any:
        def _forward_hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            return inject_tensor(output, hook, edit(extract_tensor(output, hook)))

        return _forward_hook

    def __repr__(self) -> str:
        return f"InterventionManager(hooks={list(self._hooks)})"
