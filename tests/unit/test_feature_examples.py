"""Recording the top-activating inputs per feature."""

from __future__ import annotations

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import ConfigError


def _sae(d_model: int = 8, d_sae: int = 16, k: int = 4) -> sf.TopKSAE:
    torch.manual_seed(0)
    return sf.TopKSAE(d_model, d_sae, k=k)


def _batch(uid: int, rows: int = 4, seq: int = 6, width: int = 8) -> sf.ActivationBatch:
    return sf.ActivationBatch(
        values=torch.randn(rows, seq, width),
        hook_name="h",
        uid=uid,
        sample_ids=torch.arange(uid * rows, uid * rows + rows),
        token_ids=torch.randint(0, 100, (rows, seq)),
    )


def test_records_examples_with_provenance():
    recorder = sf.FeatureExampleRecorder("ex", "h", _sae(), top_k=4)
    for uid in range(4):
        recorder.consume(_batch(uid))
    assert recorder.rows_seen == 4 * 4 * 6
    strongest = recorder.features_by_activation(1)[0]
    examples = recorder.top(strongest)
    assert examples
    assert all(e.sample_id >= 0 and e.token_id >= 0 for e in examples)
    # Strongest first.
    assert [e.activation for e in examples] == sorted(
        (e.activation for e in examples), reverse=True
    )


def test_keeps_the_true_maximum_across_batches():
    # The whole point is bounded memory with an exact answer: a spike in an
    # early batch must survive every later batch.
    sae = _sae()
    recorder = sf.FeatureExampleRecorder("ex", "h", sae, top_k=2)
    spike = torch.zeros(1, 8)
    spike[0, 0] = 50.0
    recorder.consume(sf.ActivationBatch(values=spike, hook_name="h", sample_ids=torch.tensor([7])))
    for uid in range(1, 6):
        recorder.consume(_batch(uid))

    with torch.no_grad():
        expected = float(sae.encode(spike).max())
    best = max(
        (e for f in range(sae.d_sae) for e in recorder.top(f)),
        key=lambda e: e.activation,
    )
    assert best.activation == pytest.approx(expected, rel=1e-5)
    assert best.sample_id == 7


def test_memory_is_bounded_by_top_k():
    recorder = sf.FeatureExampleRecorder("ex", "h", _sae(d_sae=32), top_k=3)
    for uid in range(20):
        recorder.consume(_batch(uid))
    assert all(len(recorder.top(f)) <= 3 for f in range(32))


def test_features_that_never_fire_report_no_examples():
    sae = _sae(d_sae=16, k=1)
    recorder = sf.FeatureExampleRecorder("ex", "h", sae, top_k=4)
    recorder.consume(_batch(0))
    empty = [f for f in range(16) if not recorder.top(f)]
    assert empty, "a k=1 top-k model should leave most features unfired"
    assert recorder.summary()["examples/coverage"] < 1.0


def test_missing_provenance_is_reported_as_unknown():
    recorder = sf.FeatureExampleRecorder("ex", "h", _sae(), top_k=2)
    recorder.consume(sf.ActivationBatch(values=torch.randn(8, 8), hook_name="h"))
    examples = [e for f in range(16) for e in recorder.top(f)]
    assert examples
    assert all(e.sample_id == -1 and e.token_id == -1 for e in examples)


def test_recording_does_not_disturb_the_autoencoder():
    sae = _sae()
    sae.train()
    before = {k: v.clone() for k, v in sae.state_dict().items()}
    recorder = sf.FeatureExampleRecorder("ex", "h", sae, top_k=2)
    recorder.consume(_batch(0))
    assert sae.training, "training mode must be restored"
    assert all(torch.equal(sae.state_dict()[k], v) for k, v in before.items())


def test_it_is_an_activation_consumer():
    # It should ride the router alongside the trainers, not need its own pass.
    sae = _sae()
    recorder = sf.FeatureExampleRecorder("ex", "h", sae, top_k=2)
    collector = sf.CollectingConsumer("c", ["h"])
    router = sf.ActivationRouter([recorder, collector], hook_names=["h"], copy_mode="checked")
    for uid in range(3):
        router.route({"h": _batch(uid)})
    router.ledger.verify()
    assert recorder.rows_seen == 3 * 4 * 6


@pytest.mark.parametrize("bad", [-1, 999])
def test_out_of_range_feature_is_rejected(bad):
    recorder = sf.FeatureExampleRecorder("ex", "h", _sae(d_sae=16), top_k=2)
    with pytest.raises(ConfigError, match="out of range"):
        recorder.top(bad)


def test_invalid_top_k():
    with pytest.raises(ConfigError, match="top_k must be"):
        sf.FeatureExampleRecorder("ex", "h", _sae(), top_k=0)
