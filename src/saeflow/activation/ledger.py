"""Delivery accounting.

The router's central promise is *every activation reaches every subscribed
consumer exactly once*. The ledger is how that promise is verified rather than
asserted: it tracks per-(consumer, hook) uid progress in O(1) memory and raises
as soon as a gap or a repeat appears.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from saeflow._internal.errors import ActivationLossError

__all__ = ["DeliveryLedger", "DeliveryRecord"]


@dataclass
class DeliveryRecord:
    """Per-(consumer, hook) delivery counters.

    Parameters
    ----------
    delivered
        Number of batches delivered.
    rows
        Number of activation vectors delivered.
    last_uid
        Highest uid delivered so far; ``-1`` before the first delivery.
    """

    delivered: int = 0
    rows: int = 0
    last_uid: int = -1


@dataclass
class DeliveryLedger:
    """Track routing completeness across consumers.

    Parameters
    ----------
    strict
        Raise on a detected gap or duplicate. When ``False`` the anomaly is
        still counted, which lets a run finish and report the problem instead
        of crashing mid-epoch.

    Examples
    --------
    >>> ledger = DeliveryLedger()
    >>> ledger.record("sae_a", "resid", uid=0, rows=128)
    >>> ledger.record("sae_a", "resid", uid=1, rows=128)
    >>> ledger.totals()["sae_a"].delivered
    2
    """

    strict: bool = True
    records: dict[tuple[str, str], DeliveryRecord] = field(default_factory=dict)
    duplicates: int = 0
    gaps: int = 0

    def record(self, consumer: str, hook: str, *, uid: int, rows: int) -> None:
        """Register one delivery.

        Parameters
        ----------
        consumer
            Consumer name.
        hook
            Hook name.
        uid
            Producer-assigned sequence number of the batch.
        rows
            Number of activation vectors in the batch.

        Raises
        ------
        ActivationLossError
            In strict mode, when ``uid`` repeats or skips ahead.
        """
        key = (consumer, hook)
        rec = self.records.setdefault(key, DeliveryRecord())
        if uid >= 0:
            if uid <= rec.last_uid:
                self.duplicates += 1
                if self.strict:
                    raise ActivationLossError(
                        f"consumer {consumer!r} received hook {hook!r} uid={uid} twice "
                        f"(last delivered uid={rec.last_uid})"
                    )
            elif rec.last_uid >= 0 and uid != rec.last_uid + 1:
                missing = uid - rec.last_uid - 1
                self.gaps += missing
                if self.strict:
                    raise ActivationLossError(
                        f"consumer {consumer!r} skipped {missing} batch(es) of hook {hook!r}: "
                        f"jumped from uid={rec.last_uid} to uid={uid}"
                    )
            rec.last_uid = max(rec.last_uid, uid)
        rec.delivered += 1
        rec.rows += rows

    def totals(self) -> dict[str, DeliveryRecord]:
        """Aggregate the per-hook records into per-consumer totals.

        Returns
        -------
        dict of str to DeliveryRecord
            One record per consumer; ``last_uid`` is the maximum across hooks.
        """
        out: dict[str, DeliveryRecord] = {}
        for (consumer, _hook), rec in self.records.items():
            agg = out.setdefault(consumer, DeliveryRecord())
            agg.delivered += rec.delivered
            agg.rows += rec.rows
            agg.last_uid = max(agg.last_uid, rec.last_uid)
        return out

    @property
    def is_clean(self) -> bool:
        """Whether no gaps or duplicates were observed."""
        return self.duplicates == 0 and self.gaps == 0

    def verify(self) -> None:
        """Raise if any anomaly was recorded.

        Raises
        ------
        ActivationLossError
            If duplicates or gaps were counted during the run.
        """
        if not self.is_clean:
            raise ActivationLossError(
                f"activation stream is not exact: {self.duplicates} duplicate(s), "
                f"{self.gaps} missing batch(es)"
            )

    def summary(self) -> Mapping[str, float]:
        """Return a flat summary suitable for logging."""
        totals = self.totals()
        out: dict[str, float] = {
            "router/duplicates": float(self.duplicates),
            "router/gaps": float(self.gaps),
            "router/consumers": float(len(totals)),
        }
        for consumer, rec in totals.items():
            out[f"router/{consumer}/batches"] = float(rec.delivered)
            out[f"router/{consumer}/rows"] = float(rec.rows)
        return out

    def state_dict(self) -> dict[str, object]:
        """Serialise the ledger for checkpointing."""
        return {
            "strict": self.strict,
            "duplicates": self.duplicates,
            "gaps": self.gaps,
            "records": {
                f"{consumer}\x1f{hook}": [rec.delivered, rec.rows, rec.last_uid]
                for (consumer, hook), rec in self.records.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore a ledger snapshot produced by :meth:`state_dict`."""
        self.strict = bool(state.get("strict", True))
        self.duplicates = int(state.get("duplicates", 0))  # type: ignore[arg-type]
        self.gaps = int(state.get("gaps", 0))  # type: ignore[arg-type]
        self.records = {}
        saved: Mapping[str, Sequence[int]] = state.get("records", {})  # type: ignore[assignment]
        for key, value in dict(saved).items():
            consumer, hook = str(key).split("\x1f", 1)
            delivered, rows, last_uid = value
            self.records[(consumer, hook)] = DeliveryRecord(
                delivered=int(delivered), rows=int(rows), last_uid=int(last_uid)
            )
