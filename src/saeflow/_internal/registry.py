"""A small, typed name registry used for plugin lookup.

Mirrors the ``register_*`` pattern used across PyTorch ecosystem libraries:
components declare themselves by name, and configuration files refer to them by
that name instead of an import path.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any, Generic, TypeVar, overload

from saeflow._internal.errors import ConfigError

__all__ = ["Registry"]

T = TypeVar("T")
#: The decorator form is identity-preserving: decorating ``class TopKSAE(SAE)``
#: must yield ``type[TopKSAE]``, not the registry's declared ``type[SAE]``.
R = TypeVar("R")


class Registry(Generic[T]):
    """A case-insensitive name -> object registry.

    Parameters
    ----------
    kind
        Human-readable name of what is being registered, used in error
        messages (for example ``"sae"`` or ``"metric"``).

    Notes
    -----
    Registering a class records the name on it as ``__saeflow_name__``, which
    is what lets a checkpoint round-trip through a name that differs from the
    class name.

    Examples
    --------
    >>> from saeflow._internal.registry import Registry
    >>> shapes: Registry[type] = Registry("shape")
    >>> @shapes.register("square")
    ... class Square:
    ...     pass
    >>> shapes.get("Square") is Square
    True
    """

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._items: dict[str, T] = {}

    @property
    def kind(self) -> str:
        """The human-readable kind of the registered objects."""
        return self._kind

    @overload
    def register(self, name: str) -> Callable[[R], R]: ...

    @overload
    def register(self, name: str, obj: T) -> T: ...

    def register(self, name: str, obj: Any = None) -> Any:
        """Register ``obj`` under ``name``.

        Usable either as a decorator (``@registry.register("name")``) or as a
        direct call (``registry.register("name", obj)``).

        Parameters
        ----------
        name
            The lookup key; matching is case-insensitive.
        obj
            The object to register. When omitted a decorator is returned.

        Returns
        -------
        object
            ``obj`` itself, or a decorator when ``obj`` is omitted.

        Raises
        ------
        ConfigError
            If ``name`` is already registered.
        """
        key = name.lower()
        if key in self._items:
            raise ConfigError(f"{self._kind} {name!r} is already registered")

        def _register(target: T) -> T:
            self._items[key] = target
            # Record the canonical name on the class so serialised configs can
            # store something the registry will actually find again. Aliases
            # applied as stacked decorators run innermost-first, so the
            # outermost -- the one written first -- wins.
            if isinstance(target, type):
                target.__saeflow_name__ = name  # type: ignore[attr-defined]
            return target

        if obj is None:
            return _register
        return _register(obj)

    def get(self, name: str) -> T:
        """Look up a registered object.

        Parameters
        ----------
        name
            The registered name (case-insensitive).

        Returns
        -------
        object
            The registered object.

        Raises
        ------
        ConfigError
            If ``name`` is not registered.
        """
        key = name.lower()
        if key not in self._items:
            raise ConfigError(
                f"unknown {self._kind} {name!r}; registered names: {sorted(self._items)}"
            )
        return self._items[key]

    def names(self) -> list[str]:
        """Return the sorted list of registered names."""
        return sorted(self._items)

    def items(self) -> Mapping[str, T]:
        """Return a read-only view of the registry contents."""
        return dict(self._items)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.lower() in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._items))

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"Registry(kind={self._kind!r}, n={len(self._items)})"
