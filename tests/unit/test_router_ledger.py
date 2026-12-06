"""Router fan-out, the delivery ledger, and the queue."""

from __future__ import annotations

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import ActivationLossError, BackpressureTimeout, ConfigError
from saeflow.activation.ledger import DeliveryLedger
from saeflow.activation.queue import SENTINEL, ActivationQueue


def make_batch(uid: int, hook: str = "h") -> sf.ActivationBatch:
    return sf.ActivationBatch(values=torch.randn(2, 4), hook_name=hook, uid=uid)


class Mutator(sf.BaseActivationConsumer):
    def consume(self, batch: sf.ActivationBatch) -> None:
        batch.values.mul_(2.0)


def test_every_consumer_sees_every_batch_once():
    a = sf.CollectingConsumer("a", ["h"])
    b = sf.CollectingConsumer("b", ["h"])
    router = sf.ActivationRouter([a, b], hook_names=["h"])
    for uid in range(5):
        router.route({"h": make_batch(uid)})
    assert [u for _, u in a.uids] == list(range(5))
    assert [u for _, u in b.uids] == list(range(5))
    router.ledger.verify()


def test_consumers_only_get_their_hooks():
    a = sf.CollectingConsumer("a", ["h1"])
    b = sf.CollectingConsumer("b", ["h1", "h2"])
    router = sf.ActivationRouter([a, b], hook_names=["h1", "h2"])
    router.route({"h1": make_batch(0, "h1"), "h2": make_batch(0, "h2")})
    assert [h for h, _ in a.uids] == ["h1"]
    assert sorted(h for h, _ in b.uids) == ["h1", "h2"]


def test_duplicate_uid_is_detected():
    router = sf.ActivationRouter([sf.CollectingConsumer("a", ["h"])], hook_names=["h"])
    router.route({"h": make_batch(0)})
    with pytest.raises(ActivationLossError, match="twice"):
        router.route({"h": make_batch(0)})


def test_gap_is_detected():
    router = sf.ActivationRouter([sf.CollectingConsumer("a", ["h"])], hook_names=["h"])
    router.route({"h": make_batch(0)})
    with pytest.raises(ActivationLossError, match="skipped"):
        router.route({"h": make_batch(3)})


def test_non_strict_ledger_counts_instead_of_raising():
    ledger = DeliveryLedger(strict=False)
    ledger.record("a", "h", uid=0, rows=1)
    ledger.record("a", "h", uid=0, rows=1)
    ledger.record("a", "h", uid=5, rows=1)
    assert (ledger.duplicates, ledger.gaps) == (1, 4)
    assert not ledger.is_clean
    with pytest.raises(ActivationLossError):
        ledger.verify()


def test_ledger_state_round_trip():
    ledger = DeliveryLedger()
    for uid in range(3):
        ledger.record("a", "h", uid=uid, rows=4)
    restored = DeliveryLedger()
    restored.load_state_dict(ledger.state_dict())
    assert restored.totals()["a"].rows == 12
    assert restored.records[("a", "h")].last_uid == 2


def test_checked_mode_catches_mutation():
    router = sf.ActivationRouter([Mutator("bad", ["h"])], hook_names=["h"], copy_mode="checked")
    with pytest.raises(ActivationLossError, match="mutated the shared activation buffer"):
        router.route({"h": make_batch(0)})


def test_clone_mode_isolates_consumers():
    victim = sf.CollectingConsumer("victim", ["h"])
    router = sf.ActivationRouter(
        [Mutator("bad", ["h"]), victim], hook_names=["h"], copy_mode="clone"
    )
    batch = make_batch(0)
    before = batch.checksum()
    router.route({"h": batch})
    assert batch.checksum() == before


def test_share_mode_is_the_default_without_strict():
    router = sf.ActivationRouter([sf.CollectingConsumer("a", ["h"])], hook_names=["h"])
    assert router.copy_mode == "share"


def test_strict_mode_selects_checked():
    sf.set_strict(True)
    try:
        router = sf.ActivationRouter([sf.CollectingConsumer("a", ["h"])], hook_names=["h"])
        assert router.copy_mode == "checked"
    finally:
        sf.set_strict(False)


def test_unknown_hook_subscription_fails_fast():
    with pytest.raises(ConfigError, match="unknown hook"):
        sf.ActivationRouter([sf.CollectingConsumer("a", ["nope"])], hook_names=["h"])


def test_duplicate_consumer_names_rejected():
    with pytest.raises(ConfigError, match="duplicate consumer name"):
        sf.ActivationRouter(
            [sf.CollectingConsumer("a", ["h"]), sf.CollectingConsumer("a", ["h"])],
            hook_names=["h"],
        )


def test_lifecycle_is_idempotent():
    consumer = sf.CollectingConsumer("a", ["h"])
    router = sf.ActivationRouter([consumer], hook_names=["h"])
    info = sf.StreamInfo(hook_names=("h",), d_model={"h": 4}, device=torch.device("cpu"))
    router.start(info)
    router.start(info)
    router.finish()
    router.finish()
    assert consumer.started and consumer.finished


def test_queue_blocks_rather_than_dropping():
    queue: ActivationQueue[int] = ActivationQueue(maxsize=1, timeout=0.05)
    queue.put(1)
    with pytest.raises(BackpressureTimeout, match="stayed full"):
        queue.put(2)
    assert queue.get() == 1


def test_queue_reports_end_of_stream():
    queue: ActivationQueue[int] = ActivationQueue(maxsize=2)
    queue.close()
    assert queue.get() is SENTINEL


def test_queue_tracks_statistics():
    queue: ActivationQueue[int] = ActivationQueue(maxsize=4)
    for i in range(3):
        queue.put(i)
    queue.get()
    metrics = queue.metrics()
    assert metrics["put_count"] == 3
    assert metrics["high_water_mark"] == 3
    assert metrics["capacity"] == 4
