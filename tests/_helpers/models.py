"""Small deterministic models used across the test suite.

Real backbones are too slow and too large for unit tests; these mimic the
structural features SAEFlow depends on (a named layer stack, tuple outputs,
timestep conditioning) at a size that runs in milliseconds on CPU.
"""

from __future__ import annotations

import torch
from torch import nn

import saeflow as sf


class ToyMLP(nn.Sequential):
    """A three-layer MLP whose hidden activation is tapped at module ``"1"``."""

    def __init__(self, d_in: int = 16, d_hidden: int = 32) -> None:
        super().__init__(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_in))


class _Block(nn.Module):
    """A transformer-ish block returning a tuple, like Hugging Face decoders."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (torch.tanh(self.linear(x)) + x,)


class ToyCausalLM(nn.Module):
    """A decoder-only model with a ``model.layers`` stack, as autodetected."""

    def __init__(self, vocab_size: int = 64, d_model: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Block(d_model) for _ in range(num_layers)])

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        hidden = self.embed(input_ids)
        for block in self.model.layers:
            hidden = block(hidden)[0]
        return hidden


class _TensorBlock(nn.Module):
    """A decoder block returning a bare tensor, as transformers 5.x does."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.linear(x)) + x


class ToyCausalLMTensorLayers(nn.Module):
    """A decoder-only model whose layers return tensors, not tuples.

    transformers 4.x decoder layers return ``(hidden, ...)`` and 5.x returns the
    tensor directly. Hook definitions have to survive both.
    """

    def __init__(self, vocab_size: int = 64, d_model: int = 16, num_layers: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TensorBlock(d_model) for _ in range(num_layers)])

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        hidden = self.embed(input_ids)
        for block in self.model.layers:
            hidden = block(hidden)
        return hidden


class _CausalLMOutput:
    """A stand-in for Hugging Face's ``CausalLMOutput``."""

    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class ToyCausalLMWithHead(nn.Module):
    """A decoder-only model with a language-modelling head.

    Downstream evaluation needs real logits over a vocabulary; the headless
    toys return hidden states, which is fine for hooking but not for a loss.
    """

    def __init__(self, vocab_size: int = 64, d_model: int = 16, num_layers: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Block(d_model) for _ in range(num_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> _CausalLMOutput:
        hidden = self.embed(input_ids)
        for block in self.model.layers:
            hidden = block(hidden)[0]
        return _CausalLMOutput(self.lm_head(hidden))


class _DiTBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(self.linear(x)) + x


class ToyDiT(nn.Module):
    """A diffusion transformer with a ``transformer_blocks`` stack."""

    def __init__(self, in_channels: int = 4, d_model: int = 16, num_blocks: int = 3) -> None:
        super().__init__()
        self.proj = nn.Linear(in_channels, d_model)
        self.time_embed = nn.Embedding(1000, d_model)
        self.transformer_blocks = nn.ModuleList([_DiTBlock(d_model) for _ in range(num_blocks)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        **_: object,
    ) -> torch.Tensor:
        batch, channels, height, width = hidden_states.shape
        tokens = hidden_states.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
        hidden = self.proj(tokens) + self.time_embed(timestep)[:, None, :]
        for block in self.transformer_blocks:
            hidden = block(hidden)
        return hidden


def toy_backbone(*, d_in: int = 16, d_hidden: int = 32, seed: int = 0) -> sf.GenericBackbone:
    """Return a seeded :class:`~saeflow.GenericBackbone` over a :class:`ToyMLP`."""
    torch.manual_seed(seed)
    return sf.GenericBackbone(ToyMLP(d_in, d_hidden), [sf.HookPoint(name="hidden", module="1")])


class ElementwiseNet(nn.Module):
    """A network whose activations are bitwise invariant to batch size.

    ``nn.Linear`` is not: GEMM blocking depends on the number of rows, so the
    same sample produces last-bit-different activations in a batch of 8 and a
    batch of 64. That is a property of the BLAS kernel, not of SAEFlow, but it
    makes bitwise chunk-invariance impossible to assert through a matmul.
    This model uses only elementwise ops, isolating SAEFlow's own behaviour.
    """

    def __init__(self, d_in: int = 16, d_hidden: int = 32, *, seed: int = 0) -> None:
        super().__init__()
        # A private generator: the caller usually builds this before the
        # experiment seeds anything, so drawing from the global RNG would make
        # the "backbone" differ between otherwise identical runs.
        generator = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(
            torch.randn(d_hidden, generator=generator) * 0.5, requires_grad=False
        )
        self.expand = nn.Module()  # a named submodule to hang the hook on
        self.expand.forward = self._expand  # type: ignore[method-assign]
        self.d_in = d_in
        self.d_hidden = d_hidden

    def _expand(self, x: torch.Tensor) -> torch.Tensor:
        repeats = -(-self.d_hidden // self.d_in)
        wide = x.repeat(*([1] * (x.ndim - 1)), repeats)[..., : self.d_hidden]
        return torch.tanh(wide * self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.expand(x)


def elementwise_backbone(*, d_in: int = 16, d_hidden: int = 32, seed: int = 0):
    """Return a backbone whose activations do not depend on batch size."""
    torch.manual_seed(seed)
    return sf.GenericBackbone(
        ElementwiseNet(d_in, d_hidden), [sf.HookPoint(name="hidden", module="expand")]
    )


def toy_source(
    *,
    num_samples: int = 512,
    d_in: int = 16,
    batch_size: int = 8,
    seed: int = 0,
    shuffle: bool = False,
    infinite: bool = True,
) -> sf.TensorDataSource:
    """Return a deterministic tensor source of the given size."""
    generator = torch.Generator().manual_seed(seed)
    data = torch.randn(num_samples, d_in, generator=generator)
    return sf.TensorDataSource(
        data, batch_size=batch_size, shuffle=shuffle, seed=seed, infinite=infinite
    )
