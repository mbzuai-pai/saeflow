"""Cataloguing what each learned feature fires on.

Training a dictionary is half the work; the other half is looking at it. The
first question anyone asks of a learned feature is which inputs drive it
hardest, and answering that needs the activation's provenance -- which sample,
which token -- carried alongside the value.

:class:`FeatureExampleRecorder` is an
:class:`~saeflow.activation.consumer.ActivationConsumer` like any other, so it
can ride the same stream as the trainers rather than requiring a second pass
over the data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from saeflow._internal.errors import ConfigError
from saeflow.activation.batch import ActivationBatch
from saeflow.activation.consumer import BaseActivationConsumer
from saeflow.activation.transform import ActivationTransform, Flatten
from saeflow.sae.base import SAE

__all__ = ["FeatureExample", "FeatureExampleRecorder"]


@dataclass(frozen=True, slots=True)
class FeatureExample:
    """One input that activated a feature.

    Parameters
    ----------
    activation
        The feature's activation value.
    sample_id
        Global dataset index of the sample, or ``-1`` when the stream carried
        no sample ids.
    token_id
        Token id at the activating position, or ``-1`` when unavailable.
    """

    activation: float
    sample_id: int = -1
    token_id: int = -1


class FeatureExampleRecorder(BaseActivationConsumer):
    """Keep the top-activating inputs for every feature.

    Parameters
    ----------
    name
        Unique identifier.
    hook_name
        The activation stream to subscribe to.
    sae
        The autoencoder whose features are being catalogued. Used in eval mode;
        this never trains anything.
    transform
        The same transform the autoencoder was trained with. Getting this wrong
        catalogues features of a distribution the model never saw.
    top_k
        Examples retained per feature.

    Examples
    --------
    >>> import torch, saeflow as sf
    >>> sae = sf.TopKSAE(8, 32, k=4)
    >>> recorder = sf.FeatureExampleRecorder("examples", "hidden", sae, top_k=4)
    >>> recorder.consume(sf.ActivationBatch(values=torch.randn(16, 8), hook_name="hidden"))
    >>> len(recorder.top(0)) <= 4
    True
    """

    def __init__(
        self,
        name: str,
        hook_name: str,
        sae: SAE,
        *,
        transform: ActivationTransform | None = None,
        top_k: int = 16,
    ) -> None:
        super().__init__(name, [hook_name])
        if top_k < 1:
            raise ConfigError(f"top_k must be >= 1, got {top_k}")
        self.hook_name = hook_name
        self.sae = sae
        self.transform = transform or Flatten()
        self.top_k = top_k
        device = sae.W_dec.device
        # Running top-k per feature, as three aligned (top_k, d_sae) tables.
        self._values = torch.full((top_k, sae.d_sae), -float("inf"), device=device)
        self._samples = torch.full((top_k, sae.d_sae), -1, dtype=torch.long, device=device)
        self._tokens = torch.full((top_k, sae.d_sae), -1, dtype=torch.long, device=device)
        self.rows_seen = 0

    @torch.no_grad()
    def consume(self, batch: ActivationBatch) -> None:
        """Encode the batch and merge its top activations into the running tables."""
        rows = self.transform(batch)
        if not rows.is_flat:
            rows = rows.flatten()
        values = rows.values.to(self._values.device, self._values.dtype)
        if values.shape[0] == 0:
            return

        was_training = self.sae.training
        self.sae.eval()
        try:
            features = self.sae.encode(values)
        finally:
            self.sae.train(was_training)

        self._merge(features, rows)
        self.rows_seen += int(values.shape[0])

    def _provenance(self, rows: ActivationBatch, n: int) -> tuple[Tensor, Tensor]:
        def _column(tensor: Tensor | None) -> Tensor:
            if tensor is None or tensor.shape[:1] != (n,):
                return torch.full((n,), -1, dtype=torch.long, device=self._samples.device)
            return tensor.reshape(-1).to(self._samples.device, torch.long)

        return _column(rows.sample_ids), _column(rows.token_ids)

    def _merge(self, features: Tensor, rows: ActivationBatch) -> None:
        n = features.shape[0]
        take = min(self.top_k, n)
        # Best `take` rows per feature in this batch, then merge with the
        # running table and keep the overall best -- O(top_k * d_sae) memory
        # regardless of how long the stream runs.
        values, index = features.topk(take, dim=0)
        samples, tokens = self._provenance(rows, n)

        merged = torch.cat([self._values, values], dim=0)
        merged_samples = torch.cat([self._samples, samples[index]], dim=0)
        merged_tokens = torch.cat([self._tokens, tokens[index]], dim=0)

        self._values, order = merged.topk(self.top_k, dim=0)
        self._samples = merged_samples.gather(0, order)
        self._tokens = merged_tokens.gather(0, order)

    def top(self, feature: int) -> list[FeatureExample]:
        """Return the recorded examples for one feature, strongest first.

        Parameters
        ----------
        feature
            Feature index.

        Returns
        -------
        list of FeatureExample
            Up to ``top_k`` examples. Features that never fired return an empty
            list rather than a list of zeros.
        """
        if not 0 <= feature < self.sae.d_sae:
            raise ConfigError(f"feature {feature} out of range for d_sae={self.sae.d_sae}")
        values = self._values[:, feature]
        keep = torch.isfinite(values) & (values > 0)
        return [
            FeatureExample(
                activation=float(values[i]),
                sample_id=int(self._samples[i, feature]),
                token_id=int(self._tokens[i, feature]),
            )
            for i in keep.nonzero(as_tuple=True)[0].tolist()
        ]

    def summary(self) -> dict[str, float]:
        """Return coverage statistics for the catalogue."""
        alive = torch.isfinite(self._values[0]) & (self._values[0] > 0)
        return {
            "examples/rows_seen": float(self.rows_seen),
            "examples/features_with_examples": float(alive.sum()),
            "examples/coverage": float(alive.float().mean()),
        }

    def features_by_activation(self, limit: int = 10) -> Sequence[int]:
        """Return the features with the strongest single activation, strongest first.

        Parameters
        ----------
        limit
            How many feature indices to return.

        Returns
        -------
        Sequence of int
            Feature indices, most strongly activating first.
        """
        best = self._values[0].clone()
        best[~torch.isfinite(best)] = -float("inf")
        return best.topk(min(limit, self.sae.d_sae)).indices.tolist()

    def __repr__(self) -> str:
        return (
            f"FeatureExampleRecorder(name={self.name!r}, hook={self.hook_name!r}, "
            f"top_k={self.top_k}, rows_seen={self.rows_seen})"
        )
