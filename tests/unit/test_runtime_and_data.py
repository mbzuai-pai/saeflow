"""Producer, runtimes, and data sources."""

from __future__ import annotations

from itertools import islice

import pytest
import torch
from tests._helpers.models import toy_backbone, toy_source

import saeflow as sf
from saeflow._internal.errors import ConfigError


def build(mode: str, *, steps: int = 6, consumers: int = 2):
    backbone = toy_backbone()
    source = toy_source(num_samples=256, batch_size=8)
    collectors = [sf.CollectingConsumer(f"c{i}", ["hidden"]) for i in range(consumers)]
    producer = sf.ActivationProducer(backbone, source, max_steps=steps)
    router = sf.ActivationRouter(collectors, hook_names=["hidden"], copy_mode="checked")
    return sf.build_runtime(producer, router, mode=mode, queue_depth=2), collectors


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_runtime_delivers_every_step_to_every_consumer(mode):
    runtime, collectors = build(mode, steps=6, consumers=3)
    stats = runtime.run()
    assert stats.steps == 6
    for collector in collectors:
        assert [uid for _, uid in collector.uids] == list(range(6))
        assert collector.started and collector.finished
    runtime.router.ledger.verify()


def test_sync_and_async_produce_identical_streams():
    outputs = []
    for mode in ("sync", "async"):
        sf.seed_everything(0)
        runtime, collectors = build(mode, steps=5, consumers=1)
        runtime.run()
        outputs.append(torch.cat([b.values.flatten() for b in collectors[0].batches]))
    assert torch.equal(outputs[0], outputs[1])


def test_runtime_reports_throughput():
    runtime, _ = build("sync", steps=4)
    stats = runtime.run()
    assert stats.rows == 4 * 8
    assert stats.rows_per_second > 0
    assert "runtime/rows_per_second" in stats.as_dict()


def test_async_runtime_records_queue_metrics():
    runtime, _ = build("async", steps=4)
    runtime.run()
    assert runtime.stats.queue["put_count"] >= 4


def test_async_runtime_propagates_producer_errors():
    class Exploding(sf.CollectingConsumer):
        pass

    class BadBackbone(sf.GenericBackbone):
        def run_model(self, batch):
            raise RuntimeError("backbone exploded")

    backbone = BadBackbone(toy_backbone().model, [sf.HookPoint(name="hidden", module="1")])
    producer = sf.ActivationProducer(backbone, toy_source(batch_size=4), max_steps=2)
    router = sf.ActivationRouter([Exploding("c", ["hidden"])], hook_names=["hidden"])
    runtime = sf.build_runtime(producer, router, mode="async")
    with pytest.raises(RuntimeError, match="backbone exploded"):
        runtime.run()


def test_unknown_runtime_mode():
    runtime, _ = build("sync", steps=1)
    with pytest.raises(ConfigError, match="unknown runtime mode"):
        sf.build_runtime(runtime.producer, runtime.router, mode="turbo")


def test_producer_state_round_trip():
    backbone = toy_backbone()
    source = toy_source(num_samples=128, batch_size=8)
    producer = sf.ActivationProducer(backbone, source, max_steps=10)
    iterator = iter(producer)
    for _ in range(3):
        next(iterator)
    state = producer.state_dict()
    assert state["next_uid"] == 3

    restored = sf.ActivationProducer(toy_backbone(), toy_source(num_samples=128, batch_size=8))
    restored.load_state_dict(state)
    assert restored.next_uid == 3
    uid, _ = next(iter(restored))
    assert uid == 3


# -- data sources --------------------------------------------------------------


def test_tensor_source_is_deterministic_under_a_seed():
    def order():
        source = sf.TensorDataSource(
            torch.arange(16).reshape(16, 1), batch_size=4, shuffle=True, seed=5
        )
        return [b["sample_ids"].tolist() for b in source]

    assert order() == order()


def test_tensor_source_drop_last():
    source = sf.TensorDataSource(torch.zeros(10, 2), batch_size=4, shuffle=False)
    assert len(list(source)) == 2
    source = sf.TensorDataSource(torch.zeros(10, 2), batch_size=4, shuffle=False, drop_last=False)
    assert len(list(source)) == 3


def test_tensor_source_infinite_loops_with_new_permutations():
    source = sf.TensorDataSource(
        torch.arange(8).reshape(8, 1), batch_size=4, shuffle=True, seed=1, infinite=True
    )
    iterator = iter(source)
    epochs = [next(iterator)["sample_ids"].tolist() for _ in range(4)]
    assert source.epoch == 1
    assert epochs[0] != epochs[2]


def test_tensor_source_resume_continues_the_stream():
    source = sf.TensorDataSource(
        torch.arange(32).reshape(32, 1), batch_size=4, shuffle=True, seed=2, infinite=True
    )
    iterator = iter(source)
    for _ in range(3):
        next(iterator)
    state = source.state_dict()
    expected = [next(iterator)["sample_ids"].tolist() for _ in range(2)]

    resumed = sf.TensorDataSource(
        torch.arange(32).reshape(32, 1), batch_size=4, shuffle=True, seed=2, infinite=True
    )
    resumed.load_state_dict(state)
    actual = [b["sample_ids"].tolist() for b in islice(resumed, 2)]
    assert actual == expected


def test_tensor_source_rejects_ragged_inputs():
    with pytest.raises(ConfigError, match="first dimension"):
        sf.TensorDataSource({"a": torch.zeros(4, 2), "b": torch.zeros(5, 2)}, batch_size=2)


def test_sharded_source_partitions_without_overlap():
    def take(rank):
        base = sf.TensorDataSource(
            torch.arange(32).reshape(32, 1), batch_size=4, shuffle=False, infinite=False
        )
        shard = sf.ShardedDataSource(base, rank=rank, world_size=4)
        return [tuple(b["sample_ids"].tolist()) for b in shard]

    shards = [take(r) for r in range(4)]
    flat = [item for shard in shards for item in shard]
    assert len(flat) == len(set(flat)) == 8


def test_sharded_source_refuses_a_world_size_change():
    base = sf.TensorDataSource(torch.zeros(8, 1), batch_size=2)
    shard = sf.ShardedDataSource(base, rank=0, world_size=2)
    state = shard.state_dict()
    other = sf.ShardedDataSource(
        sf.TensorDataSource(torch.zeros(8, 1), batch_size=2), rank=0, world_size=4
    )
    with pytest.raises(ConfigError, match="world_size"):
        other.load_state_dict(state)


def test_build_random_source_from_config():
    source = sf.build_data_source(
        sf.DataConfig(type="random", batch_size=4, kwargs={"num_samples": 32, "shape": (8,)})
    )
    batch = next(iter(source))
    assert batch["inputs"].shape == (4, 8)


def test_build_source_rejects_unknown_type():
    with pytest.raises(ConfigError, match="unknown data type"):
        sf.build_data_source(sf.DataConfig(type="mystery"))


def test_producer_does_not_consume_a_batch_past_its_budget():
    # A batch pulled and then discarded is a batch a resumed run never sees.
    backbone = toy_backbone()
    source = toy_source(num_samples=1024, batch_size=8, shuffle=False)
    producer = sf.ActivationProducer(backbone, source, max_steps=5)
    uids = [uid for uid, _ in producer]
    assert uids == list(range(5))
    assert source.state_dict()["position"] == 5 * 8


def test_producer_budget_counts_across_a_resume():
    backbone = toy_backbone()
    source = toy_source(num_samples=1024, batch_size=8, shuffle=False)
    first = sf.ActivationProducer(backbone, source, max_steps=3)
    list(first)
    state = first.state_dict()

    resumed = sf.ActivationProducer(
        toy_backbone(), toy_source(num_samples=1024, batch_size=8, shuffle=False), max_steps=5
    )
    resumed.load_state_dict(state)
    assert [uid for uid, _ in resumed] == [3, 4]
