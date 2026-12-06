# Custom autoencoders

## The contract

```python
from torch import Tensor, nn

from saeflow import SAEOutput


class SAE(nn.Module):
    def encode(self, x: Tensor) -> Tensor: ...
    def decode(self, z: Tensor) -> Tensor: ...
    def forward(self, x: Tensor) -> SAEOutput: ...
```

`SAE` already implements the parameterisation the standard family shares — encoder
matrix, decoder matrix, and a pre-encoder bias subtracted from the input and added back
at the output — plus the decoder-norm bookkeeping. Subclasses supply the nonlinearity:

```python
import torch

import saeflow as sf


@sf.SAE_REGISTRY.register("squared_relu")
class SquaredReLUSAE(sf.SAE):
    """ReLU squared, which sharpens the feature magnitude distribution."""

    def activate(self, pre_activation):
        return torch.relu(pre_activation) ** 2, {}
```

Registering makes it addressable from configuration:

```yaml
saes:
  - name: sq
    sae: {class: squared_relu, expansion_factor: 16}
```

## Adding hyper-parameters

Extend `get_config` so checkpoints can rebuild the module. (SAEFlow ships a proper
[`JumpReLUSAE`][saeflow.JumpReLUSAE] with a straight-through estimator; the sketch below
is a simpler thresholding variant, registered under its own name so it does not collide
with the built-in.)

```python
import math

from torch import nn


@sf.SAE_REGISTRY.register("soft_threshold")
class SoftThresholdSAE(sf.SAE):
    def __init__(self, d_model, d_sae, *, threshold=0.03, **kwargs):
        super().__init__(d_model, d_sae, **kwargs)
        self.log_threshold = nn.Parameter(torch.full((d_sae,), math.log(threshold)))

    def activate(self, pre_activation):
        threshold = self.log_threshold.exp()
        return pre_activation * (pre_activation > threshold), {"threshold": threshold}

    def get_config(self):
        return {**super().get_config(), "threshold": float(self.log_threshold.exp().mean())}
```

Anything you put in `aux` reaches the loss through `SAEOutput.aux`, which is how the
top-k variants pass their selected indices along.

## Losses

A loss maps `(x, output, ctx)` to a `LossOutput` whose named terms are logged
individually:

```python
@sf.training.LOSSES.register("l2_decoder")
class DecoderWeightDecay(sf.Loss):
    def __init__(self, coefficient=1e-4):
        super().__init__()
        self.coefficient = coefficient

    def forward(self, x, output, ctx):
        value = self.coefficient * ctx.sae.W_dec.pow(2).sum()
        return sf.training.LossOutput(total=value, terms={"decoder_l2": value})
```

Compose it with the built-ins:

```python
sae = sf.TopKSAE(64, 256, k=8)
sf.SAETrainer(
    "sae",
    "resid",
    sae,
    loss=[
        {"name": "reconstruction", "kind": "sum_mse"},
        {
            "name": "sparsity",
            "coefficient": {"name": "linear", "start": 0, "end": 5, "steps": 5000},
        },
        {"name": "l2_decoder", "coefficient": 1e-4},
    ],
)
```

Coefficients accept a schedule wherever they accept a number. A linear warmup on the
sparsity penalty is standard practice: applying the full penalty from step 0 collapses
the dictionary before the decoder has learned anything.

## Which architecture

| | Sparsity | Tuning | Notes |
| --- | --- | --- | --- |
| `VanillaSAE` | L1 penalty | coefficient must be tuned per layer | the baseline everything is compared to |
| `TopKSAE` | exactly `k` per row | pick `k` directly | no coefficient search; pair with the auxiliary loss |
| `BatchTopKSAE` | `k` on average | pick `k` directly | budget flows to the examples that need it |

`default_loss_for(sae)` picks the conventional pairing: reconstruction plus the auxiliary
dead-feature term for top-k variants, reconstruction plus a sparsity penalty otherwise.

## Dead features

A dictionary that loses features to permanent inactivity is smaller than configured.
Two remedies, and they suit different architectures:

- **Auxiliary loss** (`AuxiliaryTopKLoss`, on by default for top-k) asks the most-active
  dead features to reconstruct whatever the main pathway missed, so features that can
  contribute get gradient again.
- **Resampling** (`resample_dead_every=N`) re-initialises dead features outright and
  clears their optimizer momentum, which would otherwise immediately undo the reset.

Watch `features/dead_fraction`; if it climbs past a few percent and stays there,
one of the two is needed.
