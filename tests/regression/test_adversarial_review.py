"""Regressions for defects found by adversarial review of v0.1.0.

Each test names the invariant that was violated rather than the symptom, because
the symptom is usually invisible: most of these produced a run that finished,
reported clean counters, and was wrong.
"""

from __future__ import annotations

import json
import math

import pytest
import torch
from tests._helpers.models import ElementwiseNet

import saeflow as sf
from saeflow.activation.batch import checksums_equal

# -- the stream ---------------------------------------------------------------


def test_a_sharded_source_keeps_its_rank_partition_across_a_resume():
    """Sharding is a function of the *global* batch index, not a local counter.

    Restoring only the wrapped source's position restarted the modulo counter at
    zero, so every rank rotated onto a different residue class: ranks trained on
    each other's rows while each one's uid sequence stayed perfectly contiguous.
    The delivery ledger cannot see that -- it verifies per-rank contiguity.
    """

    def take(world: int, steps: int, states=None):
        seen, out = {}, {}
        for rank in range(world):
            base = sf.TensorDataSource(
                torch.arange(64).reshape(64, 1), batch_size=1, shuffle=False, infinite=True
            )
            shard = sf.ShardedDataSource(base, rank=rank, world_size=world)
            if states:
                shard.load_state_dict(states[rank])
            stream = iter(shard)
            seen[rank] = [int(next(stream)["sample_ids"][0]) for _ in range(steps)]
            out[rank] = shard.state_dict()
        return seen, out

    first, states = take(2, 5)
    second, _ = take(2, 5, states)
    consumed = {rank: first[rank] + second[rank] for rank in range(2)}
    everything = [row for rows in consumed.values() for row in rows]

    assert not set(consumed[0]) & set(consumed[1]), "ranks trained on the same rows"
    assert len(everything) == len(set(everything)), "a row was trained on twice"


def test_an_early_stop_routes_the_queued_activations_instead_of_dropping_them():
    """The async producer runs ahead; those batches are already out of the source.

    Discarding them left the producer's uid counter ahead of the ledger, which
    the next resume correctly diagnoses as missing data and refuses to start on.
    """
    source = sf.TensorDataSource(torch.randn(256, 4), batch_size=4, shuffle=False)
    producer = sf.ActivationProducer(
        sf.GenericBackbone(
            torch.nn.Sequential(torch.nn.Identity()),
            [sf.HookPoint(name="h", module="0")],
            device="cpu",
        ),
        source,
    )
    received: list[int] = []

    class Counter(sf.BaseActivationConsumer):
        def consume(self, batch) -> None:
            received.append(batch.uid)

    router = sf.ActivationRouter([Counter("counter", ["h"])], hook_names=["h"])
    runtime = sf.build_runtime(producer, router, mode="async", queue_depth=8)

    for index, _ in enumerate(runtime.stream(), start=1):
        if index >= 5:
            break

    assert router.ledger.is_clean
    assert len(received) == producer.steps, (
        f"producer emitted {producer.steps} batch(es) but only {len(received)} were routed"
    )
    assert received == sorted(set(received)), "activations were duplicated or reordered"


# -- transforms ---------------------------------------------------------------


def test_producer_batch_size_does_not_change_the_learned_normalisation():
    """``data.batch_size`` is in AutoTuner.SAFE_KEYS, so it must be inert.

    Both transforms tracked an EMA updated once per *batch*, which made the
    producer's batch size a silent hyperparameter: a 2.3x swing in input scale
    across the range the autotuner searches.
    """
    rows = torch.randn(64, 8, generator=torch.Generator().manual_seed(3))
    for build in (sf.ScaleToUnitNorm, lambda: sf.RunningStandardize(8)):
        outputs = []
        for batch_size in (8, 16, 32, 64):
            transform = build()
            transform.train()
            for start in range(0, 64, batch_size):
                transform(sf.ActivationBatch(rows[start : start + batch_size].clone(), "h"))
            outputs.append(transform.apply_values(rows.clone()))
        for other in outputs[1:]:
            assert torch.equal(outputs[0], other)


def test_only_row_selecting_transforms_declare_themselves_as_such():
    assert not sf.Flatten().selects_rows
    assert sf.SelectValidTokens().selects_rows
    assert sf.Compose([sf.Flatten(), sf.SelectValidTokens()]).selects_rows
    assert not sf.Compose([sf.Flatten(), sf.ScaleToUnitNorm()]).selects_rows


# -- buffers and counters -----------------------------------------------------


def test_restored_pending_rows_follow_the_live_rows_onto_their_device():
    """Checkpoints are written on CPU; the next live rows decide where we run.

    ``torch.cat`` refuses to mix devices -- a RuntimeError on CUDA and a
    segfault on MPS -- and persist_pending is on by default, so essentially
    every accelerator resume hit this.
    """
    buffer = sf.ActivationBuffer(batch_size=4, capacity=8, shuffle=False)
    buffer.extend(torch.randn(2, 3))
    restored = sf.ActivationBuffer(batch_size=4, capacity=8, shuffle=False)
    restored.load_state_dict(buffer.state_dict())

    restored.extend(torch.randn(6, 3))
    batch = restored.pop()
    assert batch is not None and batch.shape == (4, 3)


def test_a_non_finite_activation_does_not_poison_the_feature_counters():
    """NaN is not zero, so it counted as a firing and made every sum NaN forever."""
    stats = sf.FeatureStatistics(3)
    stats.update(torch.tensor([[float("nan"), 1.0, 0.0]]), step=0)
    assert not bool(stats.firing_count[0])
    assert bool(torch.isfinite(stats.activation_sum).all())


def test_a_checksum_survives_nan_and_notices_a_row_swap():
    nan_batch = sf.ActivationBatch(torch.tensor([[float("nan"), 2.0]]), "h")
    assert checksums_equal(nan_batch.checksum(), nan_batch.checksum())

    batch = sf.ActivationBatch(torch.tensor([[1.0, 2.0], [2.0, 1.0]]), "h")
    before = batch.checksum()
    batch.values.copy_(torch.tensor([[2.0, 1.0], [1.0, 2.0]]))
    assert not checksums_equal(batch.checksum(), before)


def test_an_empty_non_flat_batch_flattens_to_no_rows():
    assert sf.ActivationBatch(torch.zeros(0, 3, 4), "h").flatten().num_rows == 0


def test_a_source_that_can_never_yield_a_batch_says_so():
    source = sf.TensorDataSource(
        torch.randn(2, 4), batch_size=8, drop_last=True, infinite=True, shuffle=False
    )
    try:
        next(iter(source))
    except sf.ConfigError as exc:
        assert "drop_last" in str(exc)
    else:  # pragma: no cover - the failure mode is an infinite busy-loop
        raise AssertionError("expected a ConfigError instead of spinning forever")


def test_resampling_draws_the_same_replacement_rows_on_every_replica():
    """Replicas seed the global RNG as ``seed + rank`` on purpose.

    Drawing dictionary rows from it left each replica with a different model,
    after which gradient averaging averaged gradients of a model that existed on
    no rank.
    """
    drawn = []
    for rank in (0, 1):
        torch.manual_seed(7 + rank)
        sae = sf.TopKSAE(4, 8, k=2)
        torch.manual_seed(7 + rank)
        sae.reset_features_(torch.tensor([0, 3]), generator=torch.Generator().manual_seed(123))
        drawn.append(sae.W_dec.data[[0, 3]].clone())
    assert torch.equal(drawn[0], drawn[1])


def test_two_threads_can_capture_from_one_backbone():
    """The async producer and a backbone-using evaluator share a HookManager.

    Three failures interleaved: the second ``attach`` was a no-op because handles
    already existed, the first ``remove`` stripped the hooks out from under the
    other forward, and whichever finished last overwrote the buffer the other was
    about to read. A well-behaved evaluator could kill training.
    """
    import threading

    backbone = sf.GenericBackbone(
        torch.nn.Sequential(torch.nn.Linear(4, 6)),
        [sf.HookPoint(name="h", module="0")],
        device="cpu",
    )
    wrong: list[str] = []
    barrier = threading.Barrier(2)

    def hammer(marker: float) -> None:
        barrier.wait()
        for _ in range(60):
            batch = torch.full((3, 4), marker)
            captured = backbone.forward(batch)["h"]
            if not torch.allclose(captured.values, backbone.model(batch)):
                wrong.append(f"{marker}")

    threads = [threading.Thread(target=hammer, args=(m,)) for m in (1.0, 2.0)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not wrong, f"{len(wrong)} forward(s) saw another thread's activations"


def test_every_component_agrees_on_the_configured_device(tmp_path):
    """Pinning ``runtime.device`` must reach the profiler and the tuner too.

    Four of the six places that needed the device skipped the ``"auto"`` unwrap
    and called ``distributed.device()`` with no argument, so a pinned device was
    honoured by the producer and ignored by everything else -- which meant
    autotune measured throughput on one accelerator and the run used another.
    """
    config = sf.RunConfig(
        name="devices",
        output_dir=str(tmp_path),
        backbone=sf.BackboneConfig(
            type="generic", hook_points=[{"name": "hidden", "module": "expand"}], device="cpu"
        ),
        data=sf.DataConfig(
            type="random", batch_size=4, kwargs={"num_samples": 128, "shape": (16,)}
        ),
        runtime=sf.RuntimeConfig(device="cpu", max_steps=2),
        saes=[sf.SAEConfig(name="s", hook="hidden", sae={"class": "TopKSAE", "d_sae": 32, "k": 2})],
        logging=sf.LoggingConfig(console_every=0, jsonl=False),
        checkpoint=sf.CheckpointConfig(every=0, save_at_end=False),
    )
    experiment = sf.Experiment.from_config(config, model=ElementwiseNet(16, 32, seed=0))
    try:
        expected = torch.device("cpu")
        assert experiment._device() == expected
        assert experiment.profiler.device == expected
        assert experiment.scheduler.device == expected
    finally:
        experiment.close()


def test_optional_device_accepts_the_spelling_the_schema_documents():
    # config.runtime.device defaults to the string "auto", and four constructors
    # raised on it.
    for build in (sf.Profiler, sf.Scheduler):
        assert build(device="auto").device is not None
        assert build().device is None


def test_evaluation_metrics_persist_between_evaluations(tmp_path):
    """A logged metric should be the latest value, not a coincidence of cadence.

    ``evaluate()`` returns one report per evaluator that *ran*, and the trainer
    assigned that result unconditionally -- so on every step between evaluations
    the metrics were wiped, and whether a log emission carried
    ``explained_variance`` depended on its cadence happening to coincide with the
    evaluator's. They are different counters: one advances per producer step, the
    other per optimizer step. Over a 5,000-step cluster run with
    ``log_every=100`` and ``every=500`` they never aligned, and the metrics file
    recorded no evaluation metrics at all.
    """
    config = sf.RunConfig(
        name="cadence",
        output_dir=str(tmp_path),
        backbone=sf.BackboneConfig(
            type="generic", hook_points=[{"name": "hidden", "module": "expand"}], device="cpu"
        ),
        data=sf.DataConfig(
            type="random", batch_size=8, kwargs={"num_samples": 8192, "shape": (16,)}
        ),
        runtime=sf.RuntimeConfig(mode="sync", max_steps=400, device="cpu"),
        saes=[
            sf.SAEConfig(
                name="sae",
                hook="hidden",
                sae={"class": "TopKSAE", "d_sae": 64, "k": 4},
                batch_size=64,
                buffer_capacity=64,
                # Deliberately out of phase with log_every below.
                evaluators=[{"name": "metrics", "every": 7}],
            )
        ],
        logging=sf.LoggingConfig(console_every=0, jsonl=True, log_every=50),
        checkpoint=sf.CheckpointConfig(every=0, save_at_end=False),
    )
    experiment = sf.Experiment.from_config(config, model=ElementwiseNet(16, 32, seed=0))
    try:
        experiment.fit()
    finally:
        experiment.close()

    lines = (tmp_path / "cadence" / "metrics.jsonl").read_text().splitlines()
    # The file opens with a config record; only the metric emissions matter here.
    rows = [json.loads(line) for line in lines if line.strip()]
    emissions = [r for r in rows if r.get("event") == "metrics"]
    carrying = [r for r in emissions if any("metrics/" in key for key in r)]

    # Every emission after the first evaluation carries the latest values. Only
    # those before any evaluation has run legitimately lack them, and with
    # every=7 against log_every=50 that is exactly the first one.
    assert len(emissions) > 3, f"expected several emissions, got {len(emissions)}"
    assert len(carrying) >= len(emissions) - 1, (
        f"only {len(carrying)} of {len(emissions)} emissions carried evaluation metrics"
    )
    assert any("sae/metrics/explained_variance" in r for r in carrying)


def test_loss_recovered_is_undefined_when_ablation_did_no_damage():
    """The ratio only means something when removing the layer actually hurt.

    ``loss_recovered = (ablated - clean_of_reconstruction) / (ablated - clean)``.
    The guard tested ``abs(denominator)``, which catches a denominator of zero
    and lets a *negative* one through -- and then the ratio is not merely noisy
    but sign-inverted. A real run where ablation happened to *improve* the loss
    reported a confident-looking ``0.22``, as if the reconstruction had recovered
    22% of nothing.
    """

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.expand = torch.nn.Linear(4, 8)
            self.head = torch.nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.expand(x))

    backbone = sf.GenericBackbone(
        Tiny(), [sf.HookPoint(name="hidden", module="expand")], device="cpu"
    )
    batches = [torch.randn(4, 4)]

    # A loss that ignores the model makes clean, reconstructed and ablated all
    # identical, so the denominator is zero rather than positive.
    evaluator = sf.LossRecoveredEvaluator(
        batches, loss_fn=lambda output, batch: 1.0, every=None, at_end=True
    )
    report = sf.EvaluationSuite([evaluator]).run(
        sf.EvalContext(
            sae=sf.TopKSAE(8, 16, k=2),
            step=1,
            hook_name="hidden",
            backbone=backbone,
        ),
        final=True,
    )[0]
    assert report.ok, report.error
    assert math.isnan(report.metrics["loss_recovered"]), (
        "a ratio was reported even though ablation did no damage"
    )
    # The raw losses stay available: they are what a reader should look at.
    for key in ("loss_clean", "loss_reconstructed", "loss_ablated"):
        assert key in report.metrics


def _averaged_gradient(loss, splits: int) -> torch.Tensor:
    """Gradients after splitting one batch across ``splits`` replicas and averaging."""
    rows = torch.randn(16, 16, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(1)
    sae = sf.TopKSAE(16, 64, k=4)
    dead = torch.zeros(64, dtype=torch.bool)
    dead[:8] = True  # the auxiliary term only does anything when features are dead
    total = None
    for chunk in rows.chunk(splits):
        sae.zero_grad(set_to_none=True)
        context = sf.LossContext(step=0, sae=sae, dead_features=dead, dead_count=8)
        loss(chunk, sae(chunk), context).total.backward()
        flat = torch.cat([p.grad.reshape(-1) for p in sae.parameters() if p.grad is not None])
        total = flat if total is None else total + flat
    assert total is not None
    return total / splits


@pytest.mark.parametrize(
    ("label", "loss", "batch_global"),
    [
        ("reconstruction sum_mse", sf.ReconstructionLoss(kind="sum_mse"), False),
        ("auxk normalize=False", sf.AuxiliaryTopKLoss(normalize=False), False),
        ("auxk normalize=True", sf.AuxiliaryTopKLoss(normalize=True), True),
        ("reconstruction normalized_mse", sf.ReconstructionLoss(kind="normalized_mse"), True),
    ],
)
def test_batch_global_losses_are_declared_and_the_others_really_are_separable(
    label, loss, batch_global
):
    """Gradient averaging reproduces the larger batch only for row-separable terms.

    The README claimed one exception to multi-GPU equivalence, ``BatchTopKSAE``.
    There are three, and the second is on by default: ``AuxiliaryTopKLoss``
    divides the auxiliary error by the batch's total error, so each replica
    normalises by its own shard. Measured divergence between one rank and two is
    ~1.6e-01 against ~8e-08 for a separable term.

    The distributed equivalence test could not see it. Its
    ``dead_feature_window`` is 10,000 and it runs 24 steps, so no feature is ever
    dead and the auxiliary term short-circuits to zero -- it asserted the
    equivalence while never executing what breaks it.
    """
    assert loss.is_batch_global is batch_global, f"{label} declares the wrong thing"

    one, two = _averaged_gradient(loss, 1), _averaged_gradient(loss, 2)
    divergence = float((one - two).norm() / one.norm().clamp_min(1e-12))
    if batch_global:
        assert divergence > 1e-3, f"{label} is declared batch-global but did not diverge"
    else:
        assert divergence < 1e-5, f"{label} is declared separable but diverged by {divergence:.2e}"


def test_the_default_topk_objective_is_batch_global():
    # The exception the README used to omit, reachable without configuring anything.
    assert sf.default_loss_for(sf.TopKSAE(16, 64, k=4)).is_batch_global
    assert not sf.default_loss_for(sf.VanillaSAE(16, 64)).is_batch_global


def test_the_autotune_probe_measures_the_configured_workload(tmp_path):
    """The benchmark must exercise what the run will actually do.

    Two ways it did not. The probe router hardcoded ``copy_mode="share"`` while
    ``runtime.copy_mode`` is in ``AutoTuner.SAFE_KEYS`` and searched, so every
    candidate measured identically and the tuner chose on noise -- possibly
    ``checked``, which costs several times ``share``. And the probe trainers
    were built without the transform or the loss, so a row-dropping transform,
    which changes how fast the buffer fills and therefore the optimizer-step
    rate, was absent from the measurement.
    """
    backbone = sf.GenericBackbone(
        ElementwiseNet(16, 32, seed=0),
        [sf.HookPoint(name="hidden", module="expand")],
        device="cpu",
    )
    source = sf.TensorDataSource(torch.randn(2048, 16), batch_size=8, shuffle=False, infinite=True)
    transform = sf.Compose([sf.Flatten(), sf.ScaleToUnitNorm()])
    trainer = sf.SAETrainer(
        "topk",
        "hidden",
        sf.TopKSAE(32, 64, k=4),
        batch_size=32,
        buffer_capacity=32,
        transform=transform,
        loss=[{"name": "reconstruction", "kind": "mse"}],
    )
    experiment = sf.Experiment(
        backbone=backbone, source=source, trainers=[trainer], log_every=10_000
    )
    try:
        probe = experiment._clone_trainers()[0]
        assert type(probe.transform) is type(trainer.transform), "probe dropped the transform"
        assert type(probe.loss) is type(trainer.loss), "probe dropped the loss"
        # A deep copy: a probe must not write into the live running statistics.
        assert probe.transform is not trainer.transform
    finally:
        experiment.close()
