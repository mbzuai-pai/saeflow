"""Fan-out of activation batches to subscribed consumers.

The router is deliberately ignorant of sparse autoencoders. It resolves hook
subscriptions, hands each consumer the batches it asked for, and proves --
through :class:`~saeflow.activation.ledger.DeliveryLedger` -- that nothing was
dropped or delivered twice.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

from saeflow._internal.errors import ActivationLossError, ConfigError
from saeflow._internal.flags import strict_enabled
from saeflow._internal.logging_utils import get_logger
from saeflow.activation.batch import ActivationBatch, checksums_equal
from saeflow.activation.consumer import ActivationConsumer, StreamInfo
from saeflow.activation.ledger import DeliveryLedger

__all__ = ["ActivationRouter", "CopyMode"]

_log = get_logger(__name__)

CopyMode = Literal["share", "clone", "checked"]


class ActivationRouter:
    """Route activation batches to the consumers subscribed to each hook.

    Parameters
    ----------
    consumers
        The consumers to serve. Names must be unique.
    hook_names
        The hooks the runtime will produce. Used to validate subscriptions up
        front, so a typo in a hook name fails at construction rather than
        after the first expensive backbone forward.
    copy_mode
        How to protect consumers from each other:

        ``"share"``
            Hand every consumer the same tensor (zero copy). Fastest, and
            correct as long as consumers respect the read-only contract.
        ``"clone"``
            Give each consumer its own copy. Slowest, always safe.
        ``"checked"``
            Share the tensor but verify with a checksum that no consumer
            mutated it. Used by tests and by strict mode.

        ``None`` selects ``"checked"`` when :func:`saeflow._internal.flags.strict_enabled`
        is on and ``"share"`` otherwise.
    warn_unsubscribed
        Warn once per hook that is produced but that nothing consumes. The
        backbone is paying to compute those activations, so the usual cause
        is a stale hook point left in a configuration.
    strict_delivery
        Raise immediately on a detected gap or duplicate.

    Examples
    --------
    >>> from saeflow.activation.consumer import CollectingConsumer
    >>> import torch
    >>> consumer = CollectingConsumer("probe", ["resid"])
    >>> router = ActivationRouter([consumer], hook_names=["resid"])
    >>> router.route({"resid": ActivationBatch(torch.zeros(2, 4), "resid", uid=0)})
    1
    >>> consumer.num_rows
    2
    """

    def __init__(
        self,
        consumers: Sequence[ActivationConsumer],
        *,
        hook_names: Iterable[str],
        copy_mode: CopyMode | None = None,
        warn_unsubscribed: bool = True,
        strict_delivery: bool = True,
    ) -> None:
        self._hook_names = tuple(dict.fromkeys(hook_names))
        if not self._hook_names:
            raise ConfigError("ActivationRouter needs at least one hook name")
        self._consumers: dict[str, ActivationConsumer] = {}
        for consumer in consumers:
            if consumer.name in self._consumers:
                raise ConfigError(f"duplicate consumer name {consumer.name!r}")
            unknown = set(consumer.hook_names) - set(self._hook_names)
            if unknown:
                raise ConfigError(
                    f"consumer {consumer.name!r} subscribes to unknown hook(s) {sorted(unknown)}; "
                    f"the runtime produces {list(self._hook_names)}"
                )
            self._consumers[consumer.name] = consumer

        self._subscriptions: dict[str, list[ActivationConsumer]] = {
            hook: [c for c in self._consumers.values() if hook in c.hook_names]
            for hook in self._hook_names
        }
        unused = [hook for hook, subs in self._subscriptions.items() if not subs]
        if unused and warn_unsubscribed:
            _log.warning(
                "hook(s) %s have no subscribers; the backbone will pay for them anyway", unused
            )

        self.copy_mode: CopyMode = copy_mode or ("checked" if strict_enabled() else "share")
        self.ledger = DeliveryLedger(strict=strict_delivery)
        self._started = False

    # -- introspection -----------------------------------------------------

    @property
    def consumers(self) -> tuple[ActivationConsumer, ...]:
        """The registered consumers, in registration order."""
        return tuple(self._consumers.values())

    @property
    def hook_names(self) -> tuple[str, ...]:
        """Hooks this router can route."""
        return self._hook_names

    def subscribers(self, hook_name: str) -> tuple[ActivationConsumer, ...]:
        """Return the consumers subscribed to ``hook_name``."""
        return tuple(self._subscriptions.get(hook_name, ()))

    # -- lifecycle ---------------------------------------------------------

    def start(self, info: StreamInfo) -> None:
        """Notify every consumer that the stream is starting. Idempotent."""
        if self._started:
            return
        for consumer in self._consumers.values():
            consumer.on_stream_start(info)
        self._started = True

    def finish(self) -> None:
        """Notify every consumer that the stream ended. Idempotent."""
        if not self._started:
            return
        for consumer in self._consumers.values():
            consumer.on_stream_end()
        self._started = False

    # -- routing -----------------------------------------------------------

    def route(self, batches: Mapping[str, ActivationBatch]) -> int:
        """Deliver one step's activations to every subscribed consumer.

        Parameters
        ----------
        batches
            Hook name to batch, as produced by one backbone forward.

        Returns
        -------
        int
            Number of ``(consumer, batch)`` deliveries performed.

        Raises
        ------
        ActivationLossError
            In ``"checked"`` copy mode, if a consumer mutated a shared tensor;
            or, with strict delivery, if a uid gap or duplicate is detected.
        """
        deliveries = 0
        for hook_name, batch in batches.items():
            subscribers = self._subscriptions.get(hook_name)
            if not subscribers:
                continue
            if batch.hook_name != hook_name:
                raise ConfigError(
                    f"batch labelled {batch.hook_name!r} was routed under key {hook_name!r}"
                )

            before = batch.checksum() if self.copy_mode == "checked" else None
            rows = batch.num_rows
            for consumer in subscribers:
                payload = batch.clone() if self.copy_mode == "clone" else batch
                consumer.consume(payload)
                self.ledger.record(consumer.name, hook_name, uid=batch.uid, rows=rows)
                deliveries += 1
                if before is not None and not checksums_equal(batch.checksum(), before):
                    raise ActivationLossError(
                        f"consumer {consumer.name!r} mutated the shared activation buffer for "
                        f"hook {hook_name!r}. Activation batches are read-only: use out-of-place "
                        "operations, or set copy_mode='clone' if a copy is genuinely required."
                    )
        return deliveries

    def __repr__(self) -> str:
        return (
            f"ActivationRouter(consumers={[c.name for c in self._consumers.values()]}, "
            f"hooks={list(self._hook_names)}, copy_mode={self.copy_mode!r})"
        )
