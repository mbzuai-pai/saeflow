"""The invariants from the testing contract.

Each test here corresponds to one line of the contract in the design document.
They are integration tests on purpose: the invariants are properties of the
assembled system, and unit tests of the parts cannot establish them.
"""

from __future__ import annotations

import pytest
import torch
from tests._helpers.models import elementwise_backbone, toy_backbone, toy_source

import saeflow as sf
from saeflow._internal.errors import ActivationLossError

D_HIDDEN = 32


class RecordingTrainer(sf.SAETrainer):
    """A trainer that keeps every microbatch it optimised on."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.microbatches: list[torch.Tensor] = []

    def train_step(self, x: torch.Tensor):
        self.microbatches.append(x.detach().clone())
        return super().train_step(x)


def make_trainer(name: str, *, seed: int = 0, batch_size: int = 16, **kwargs) -> sf.SAETrainer:
    torch.manual_seed(seed)
    return sf.SAETrainer(
        name,
        "hidden",
        sf.TopKSAE(D_HIDDEN, 64, k=4),
        batch_size=batch_size,
        buffer_capacity=kwargs.pop("buffer_capacity", batch_size * 2),
        lr=1e-3,
        **kwargs,
    )


def run(
    trainers,
    *,
    steps: int,
    data_batch: int = 8,
    mode: str = "sync",
    copy_mode=None,
    queue_depth: int = 2,
    batch_invariant: bool = False,
):
    backbone = elementwise_backbone() if batch_invariant else toy_backbone()
    source = toy_source(num_samples=4096, batch_size=data_batch, shuffle=False)
    producer = sf.ActivationProducer(backbone, source, max_steps=steps)
    router = sf.ActivationRouter(trainers, hook_names=["hidden"], copy_mode=copy_mode)
    runtime = sf.build_runtime(producer, router, mode=mode, queue_depth=queue_depth)
    stats = runtime.run()
    return runtime, stats


# -- 1 & 2: exactly-once delivery ------------------------------------------------


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_every_activation_reaches_every_consumer_exactly_once(mode):
    collectors = [sf.CollectingConsumer(f"c{i}", ["hidden"]) for i in range(4)]
    runtime, stats = run(collectors, steps=25, mode=mode, copy_mode="checked")

    runtime.router.ledger.verify()
    assert runtime.router.ledger.is_clean
    for collector in collectors:
        assert [uid for _, uid in collector.uids] == list(range(25))
        assert collector.num_rows == stats.rows
    assert stats.deliveries == 25 * len(collectors)


def test_no_activation_is_dropped_under_backpressure():
    class Slow(sf.CollectingConsumer):
        def consume(self, batch: sf.ActivationBatch) -> None:
            # Force the queue to fill so the producer must block rather than drop.
            torch.randn(256, 256) @ torch.randn(256, 256)
            super().consume(batch)

    slow = Slow("slow", ["hidden"], store_values=False)
    backbone = toy_backbone()
    source = toy_source(num_samples=2048, batch_size=8, shuffle=False)
    producer = sf.ActivationProducer(backbone, source, max_steps=40)
    router = sf.ActivationRouter([slow], hook_names=["hidden"])
    runtime = sf.AsyncActivationRuntime(producer, router, queue_depth=1, timeout=30.0)
    runtime.run()

    assert [uid for _, uid in slow.uids] == list(range(40))
    runtime.router.ledger.verify()
    assert runtime.stats.queue["put_block_seconds"] >= 0.0


def test_ledger_detects_a_replayed_batch():
    router = sf.ActivationRouter([sf.CollectingConsumer("c", ["hidden"])], hook_names=["hidden"])
    batch = sf.ActivationBatch(values=torch.zeros(2, D_HIDDEN), hook_name="hidden", uid=0)
    router.route({"hidden": batch})
    with pytest.raises(ActivationLossError):
        router.route({"hidden": batch})


# -- 3 & 5: consumer isolation ---------------------------------------------------


def test_a_consumers_transform_cannot_affect_another():
    solo = make_trainer("target", seed=11)
    run([solo], steps=30)

    noisy = sf.SAETrainer(
        "noisy",
        "hidden",
        sf.VanillaSAE(D_HIDDEN, 128),
        batch_size=8,
        buffer_capacity=16,
        transform=[{"name": "scale_to_unit_norm"}, {"name": "cast_dtype", "dtype": "float64"}],
    )
    shared = make_trainer("target", seed=11)
    run([noisy, shared], steps=30)

    assert torch.equal(solo.sae.W_dec, shared.sae.W_dec)
    assert torch.equal(solo.sae.W_enc, shared.sae.W_enc)
    assert solo.step == shared.step


def test_a_mutating_consumer_is_caught_rather_than_corrupting_its_neighbour():
    class Vandal(sf.BaseActivationConsumer):
        def consume(self, batch: sf.ActivationBatch) -> None:
            batch.values.mul_(0.0)

    with pytest.raises(ActivationLossError, match="mutated the shared activation buffer"):
        run([Vandal("vandal", ["hidden"]), make_trainer("victim")], steps=3, copy_mode="checked")


# -- 6: execution strategy is semantically inert ---------------------------------


def _recording(seed: int) -> RecordingTrainer:
    torch.manual_seed(seed)
    return RecordingTrainer(
        "sae",
        "hidden",
        sf.TopKSAE(D_HIDDEN, 64, k=4),
        batch_size=16,
        buffer_capacity=32,
        lr=1e-3,
    )


@pytest.mark.parametrize(("data_batch", "steps"), [(8, 32), (16, 16), (32, 8), (64, 4)])
def test_producer_batch_size_does_not_change_the_microbatch_sequence(data_batch, steps):
    """The row stream the SAE trains on is independent of producer batching.

    This is the property that makes autotuning ``data.batch_size`` safe, so it
    is asserted bitwise against a backbone whose activations do not themselves
    depend on batch size.
    """
    reference = _recording(seed=5)
    run([reference], steps=32, data_batch=8, batch_invariant=True)

    candidate = _recording(seed=5)
    run([candidate], steps=steps, data_batch=data_batch, batch_invariant=True)

    assert candidate.step == reference.step == len(reference.microbatches)
    assert all(
        torch.equal(a, b)
        for a, b in zip(reference.microbatches, candidate.microbatches, strict=True)
    )
    assert torch.equal(candidate.sae.W_dec, reference.sae.W_dec)
    assert torch.equal(candidate.sae.b_enc, reference.sae.b_enc)


@pytest.mark.parametrize(("data_batch", "steps"), [(16, 16), (64, 4)])
def test_producer_batch_size_leaves_a_real_backbone_within_float_tolerance(data_batch, steps):
    """With a matmul backbone the agreement is close, not bitwise.

    ``nn.Linear`` reassociates differently for different row counts, so the
    activations themselves differ in the last bits. The residual is BLAS
    behaviour, not routing: the microbatch *sequence* is identical either way.
    """
    reference = make_trainer("sae", seed=5)
    run([reference], steps=32, data_batch=8)

    candidate = make_trainer("sae", seed=5)
    run([candidate], steps=steps, data_batch=data_batch)

    assert candidate.step == reference.step
    assert torch.allclose(candidate.sae.W_dec, reference.sae.W_dec, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("data_batch", [8, 16, 64])
def test_producer_batch_size_does_not_change_sample_order(data_batch):
    """Every producer batch size yields the same samples in the same order."""
    collector = sf.CollectingConsumer("c", ["hidden"])
    run([collector], steps=256 // data_batch, data_batch=data_batch)
    order = torch.cat([b.valid_rows().sample_ids for b in collector.batches])
    assert order.tolist() == list(range(256))


def test_async_matches_sync_bitwise():
    # Was parametrised over ["sync", "async"] against a reference that was always
    # sync, so half the test compared sync to itself.
    reference = make_trainer("sae", seed=6)
    run([reference], steps=24, mode="sync")
    candidate = make_trainer("sae", seed=6)
    run([candidate], steps=24, mode="async", copy_mode="clone")
    assert torch.equal(candidate.sae.W_dec, reference.sae.W_dec)


@pytest.mark.parametrize("queue_depth", [1, 8])
def test_an_interrupted_async_run_still_delivers_what_it_produced(queue_depth):
    """The producer runs ahead; an early stop must not throw that work away.

    Every exactly-once test drives the runtime to natural exhaustion, which is
    the one path on which this cannot fail. The queued batches have already been
    taken out of the data source, so dropping them puts the producer ahead of the
    ledger and the next resume refuses to start.
    """
    collector = sf.CollectingConsumer("c", ["hidden"], store_values=False)
    backbone = toy_backbone()
    source = toy_source(num_samples=4096, batch_size=8, shuffle=False)
    producer = sf.ActivationProducer(backbone, source, max_steps=50)
    router = sf.ActivationRouter([collector], hook_names=["hidden"])
    runtime = sf.build_runtime(producer, router, mode="async", queue_depth=queue_depth)

    for index, _ in enumerate(runtime.stream(), start=1):
        if index >= 10:
            break

    runtime.router.ledger.verify()
    assert [uid for _, uid in collector.uids] == list(range(producer.steps))


#: One entry per knob in AutoTuner.SAFE_KEYS: the run() keyword that carries it,
#: two values to compare, and the step count for each so the row budget matches.
INERT_KNOBS = [
    ("data.batch_size", "data_batch", (8, 16), (64, 32)),
    ("runtime.queue_depth", "queue_depth", (1, 8), (32, 32)),
    ("runtime.mode", "mode", ("sync", "async"), (32, 32)),
    ("runtime.copy_mode", "copy_mode", ("share", "clone"), (32, 32)),
]


@pytest.mark.parametrize(
    ("key", "field", "values", "steps"), INERT_KNOBS, ids=[k for k, *_ in INERT_KNOBS]
)
def test_each_autotune_knob_is_actually_inert(key, field, values, steps):
    """Prove inertness by exercising it, not by restating the allowlist.

    The previous test asserted a set literal equalled ``AutoTuner.SAFE_KEYS``,
    which passes no matter how non-inert those knobs are -- and one of them was
    not. ``steps`` is scaled with the batch size so the two runs see the same
    rows, which is what the tuner itself does when it changes that knob.
    """
    weights = []
    for value, step_count in zip(values, steps, strict=True):
        trainer = make_trainer("sae", seed=11)
        run([trainer], steps=step_count, batch_invariant=True, **{field: value})
        weights.append(trainer.sae.W_dec.clone())
    assert torch.equal(weights[0], weights[1]), f"{key} changed the trained weights"


def test_a_stateful_transform_takes_batch_size_out_of_the_search():
    """The one knob whose inertness has a condition.

    A running normalisation applies whatever estimate it held when a row arrived,
    so the same rows regrouped into different producer batches get slightly
    different scaling early on. The tuner drops the knob rather than tune the run
    into different results.
    """
    stateless = sf.AutoTuner.safe_keys_for([sf.Flatten()])
    stateful = sf.AutoTuner.safe_keys_for([sf.Compose([sf.Flatten(), sf.ScaleToUnitNorm()])])
    assert stateless == sf.AutoTuner.SAFE_KEYS
    assert stateful == sf.AutoTuner.SAFE_KEYS - {"data.batch_size"}

    weights = []
    for value, step_count in ((8, 64), (16, 32)):
        trainer = make_trainer(
            "sae", seed=11, transform=sf.Compose([sf.Flatten(), sf.ScaleToUnitNorm()])
        )
        run([trainer], steps=step_count, data_batch=value, batch_invariant=True)
        weights.append(trainer.sae.W_dec.clone())
    assert not torch.equal(weights[0], weights[1]), (
        "batch size no longer perturbs a stateful transform; if that is now exact, "
        "put data.batch_size back into safe_keys_for unconditionally"
    )


def test_the_inertness_tests_cover_every_advertised_knob():
    # Derived from the parametrize list, not written out again. A hand-kept
    # second copy is how the queue_depth row came to be listed as covered while
    # run() ignored the value and compared a run against itself.
    covered = {key for key, *_ in INERT_KNOBS}
    assert covered == sf.AutoTuner.SAFE_KEYS, (
        "AutoTuner.SAFE_KEYS changed; add the new knob to "
        "test_each_autotune_knob_is_actually_inert rather than only to the allowlist"
    )


# -- 7: evaluator failures are contained -----------------------------------------


def test_a_failing_evaluator_cannot_change_training():
    @sf.evaluator(every=3)
    def explode(ctx: sf.EvalContext) -> dict[str, float]:
        torch.randn(1024)  # perturbs the global RNG before failing
        raise RuntimeError("evaluator blew up")

    clean = make_trainer("sae", seed=7)
    run([clean], steps=20)

    watched = make_trainer("sae", seed=7, evaluators=[explode])
    run([watched], steps=20)

    assert torch.equal(watched.sae.W_dec, clean.sae.W_dec)
    assert watched.step == clean.step
    assert any(not report.ok for report in watched.last_reports)


def test_a_successful_evaluator_also_leaves_training_untouched():
    clean = make_trainer("sae", seed=8)
    run([clean], steps=20)
    watched = make_trainer("sae", seed=8, evaluators=[{"name": "metrics", "every": 2}])
    run([watched], steps=20)
    assert torch.equal(watched.sae.W_dec, clean.sae.W_dec)
    assert watched.last_reports and watched.last_reports[0].ok
