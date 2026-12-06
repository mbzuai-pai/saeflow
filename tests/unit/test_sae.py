"""Sparse autoencoder architectures."""

from __future__ import annotations

import pytest
import torch

import saeflow as sf
from saeflow._internal.errors import CheckpointError, ConfigError

ARCHITECTURES = [
    (sf.VanillaSAE, {}),
    (sf.TopKSAE, {"k": 4}),
    (sf.BatchTopKSAE, {"k": 4}),
]


@pytest.mark.parametrize(("cls", "kwargs"), ARCHITECTURES)
def test_forward_shapes(cls, kwargs):
    sae = cls(8, 32, **kwargs)
    out = sae(torch.randn(10, 8))
    assert out.reconstruction.shape == (10, 8)
    assert out.features.shape == (10, 32)
    assert out.pre_activation.shape == (10, 32)


@pytest.mark.parametrize(("cls", "kwargs"), ARCHITECTURES)
def test_encode_decode_round_trip(cls, kwargs):
    sae = cls(8, 32, **kwargs)
    x = torch.randn(6, 8)
    assert torch.allclose(sae.decode(sae.encode(x)), sae(x).reconstruction, atol=1e-6)


@pytest.mark.parametrize(("cls", "kwargs"), ARCHITECTURES)
def test_config_round_trip(cls, kwargs, tmp_path):
    sae = cls(8, 32, **kwargs)
    path = sae.save_pretrained(tmp_path)
    restored = sf.SAE.load_pretrained(path)
    assert type(restored) is cls
    assert restored.get_config() == sae.get_config()
    assert torch.equal(restored.W_dec, sae.W_dec)


def test_topk_enforces_exact_l0():
    sae = sf.TopKSAE(8, 64, k=5)
    assert int(sae(torch.randn(32, 8)).l0) == 5


def test_topk_rejects_out_of_range_k():
    with pytest.raises(ConfigError, match=r"k must be in"):
        sf.TopKSAE(8, 16, k=17)


def test_batch_topk_respects_the_global_budget():
    sae = sf.BatchTopKSAE(8, 64, k=4)
    sae.train()
    out = sae(torch.randn(20, 8))
    assert int((out.features != 0).sum()) <= 4 * 20


def test_batch_topk_uses_a_threshold_in_eval():
    sae = sf.BatchTopKSAE(8, 64, k=4)
    sae.train()
    sae(torch.randn(64, 8))
    assert float(sae.threshold) > 0
    sae.eval()
    sae(torch.randn(4, 8))  # must not raise on a batch smaller than k


def test_decoder_normalisation():
    sae = sf.VanillaSAE(8, 32)
    sae.W_dec.data *= 5.0
    sae.normalize_decoder_()
    assert torch.allclose(sae.decoder_norms(), torch.ones(32), atol=1e-6)


def test_parallel_gradient_component_is_removed():
    sae = sf.VanillaSAE(8, 32)
    sae.normalize_decoder_()
    sae.W_dec.grad = sae.W_dec.data.clone()  # purely parallel
    sae.remove_parallel_decoder_grad_()
    assert float(sae.W_dec.grad.abs().max()) < 1e-6


def test_parallel_projection_is_a_no_op_when_unconstrained():
    sae = sf.VanillaSAE(8, 32, normalize_decoder=False)
    sae.W_dec.grad = torch.ones_like(sae.W_dec)
    sae.remove_parallel_decoder_grad_()
    assert torch.equal(sae.W_dec.grad, torch.ones_like(sae.W_dec))


def test_reset_features_reinitialises_only_the_named_ones():
    sae = sf.TopKSAE(8, 32, k=4)
    before = sae.W_dec.data.clone()
    assert sae.reset_features_(torch.tensor([0, 5])) == 2
    assert not torch.equal(sae.W_dec.data[0], before[0])
    assert torch.equal(sae.W_dec.data[1], before[1])
    assert torch.allclose(sae.W_dec.data[0].norm(), torch.tensor(1.0), atol=1e-6)


def test_reset_features_accepts_a_mask():
    sae = sf.TopKSAE(8, 32, k=4)
    mask = torch.zeros(32, dtype=torch.bool)
    mask[3] = True
    assert sae.reset_features_(mask) == 1


def test_reset_features_on_empty_index_is_a_no_op():
    sae = sf.TopKSAE(8, 32, k=4)
    assert sae.reset_features_(torch.zeros(32, dtype=torch.bool)) == 0


def test_set_decoder_bias_validates_shape():
    sae = sf.VanillaSAE(8, 32)
    with pytest.raises(ConfigError, match="must have shape"):
        sae.set_decoder_bias_(torch.zeros(9))


def test_build_sae_expands_expansion_factor():
    sae = sf.build_sae({"class": "TopKSAE", "expansion_factor": 4, "k": 2}, d_model=16)
    assert (sae.d_model, sae.d_sae) == (16, 64)


def test_build_sae_requires_a_class():
    with pytest.raises(ConfigError, match="needs a 'class' key"):
        sf.build_sae({"d_sae": 16})


def test_load_pretrained_rejects_a_future_format(tmp_path):
    path = tmp_path / "sae.pt"
    torch.save({"format_version": 99, "config": {}, "state_dict": {}}, path)
    with pytest.raises(CheckpointError, match="format version"):
        sf.SAE.load_pretrained(path)


def test_load_pretrained_reports_a_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="no SAE checkpoint"):
        sf.SAE.load_pretrained(tmp_path / "absent.pt")


def test_tied_init_matches_the_decoder():
    sae = sf.VanillaSAE(8, 32, tied_init=True)
    assert torch.allclose(sae.W_enc, sae.W_dec.T)


def test_gradients_flow_to_every_parameter():
    sae = sf.TopKSAE(8, 32, k=4)
    sae(torch.randn(16, 8)).reconstruction.pow(2).sum().backward()
    assert all(p.grad is not None for p in sae.parameters())


@pytest.mark.parametrize(("cls", "kwargs"), ARCHITECTURES)
def test_parameters_are_contiguous(cls, kwargs):
    # NCCL/RCCL reject non-contiguous tensors outright, so a non-contiguous
    # parameter is a distributed run that dies on its first broadcast.
    sae = cls(8, 32, **kwargs)
    offenders = [n for n, p in sae.named_parameters() if not p.is_contiguous()]
    assert offenders == []
    buffers = [n for n, b in sae.named_buffers() if not b.is_contiguous()]
    assert buffers == []


def test_tied_init_stays_contiguous():
    sae = sf.VanillaSAE(8, 32, tied_init=True)
    assert sae.W_enc.is_contiguous()
    assert torch.allclose(sae.W_enc, sae.W_dec.T)
