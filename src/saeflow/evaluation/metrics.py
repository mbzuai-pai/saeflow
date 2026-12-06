"""Metrics: pure numeric computation, no scheduling.

A :class:`Metric` turns tensors into numbers and does nothing else -- it never
decides when to run, never touches training state, never logs. Scheduling and
data collection belong to :mod:`saeflow.evaluation.evaluator`. Keeping the two
apart is what lets the same metric be used inside a training step, inside a
periodic evaluation, and inside an offline analysis script.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from saeflow._internal.errors import ConfigError
from saeflow._internal.registry import Registry

if TYPE_CHECKING:  # pragma: no cover
    from saeflow.sae.base import SAE, SAEOutput
    from saeflow.training.stats import FeatureStatistics

__all__ = [
    "METRICS",
    "ActivationFrequency",
    "CosineReconstruction",
    "DeadFeatureFraction",
    "DecoderCosineSimilarity",
    "ExplainedVariance",
    "FeatureOrthogonality",
    "L0Sparsity",
    "L1Norm",
    "Metric",
    "MetricInput",
    "NormalizedReconstructionError",
    "ReconstructionMSE",
    "build_metric",
    "default_metrics",
]

METRICS: Registry[type[Metric]] = Registry("metric")


@dataclass(slots=True)
class MetricInput:
    """Everything a metric might need.

    Metrics take what they need and return ``{}`` when a required field is
    missing, so a metric list can mix batch-level and model-level metrics
    without the caller having to sort them.

    Parameters
    ----------
    x
        Input activations, shape ``(n, d_model)``.
    output
        The SAE's output for ``x``.
    sae
        The autoencoder itself, for metrics over its weights.
    stats
        Running feature statistics, for metrics over the training history.
    step
        Current optimizer step.
    dead_feature_window
        Inactivity window, in steps, used by dead-feature metrics.
    """

    x: Tensor | None = None
    output: SAEOutput | None = None
    sae: SAE | None = None
    stats: FeatureStatistics | None = None
    step: int = 0
    dead_feature_window: int = 10_000


class Metric(ABC):
    """Base class for metrics.

    Parameters
    ----------
    name
        Prefix for the returned keys. Defaults to the class's registered name.
    """

    #: Default key prefix; overridden per subclass.
    default_name = "metric"

    def __init__(self, name: str | None = None) -> None:
        self.name = name or self.default_name

    @abstractmethod
    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Compute the metric. Implemented by subclasses.

        Parameters
        ----------
        inp
            The available tensors and state.

        Returns
        -------
        dict of str to float
            Named scalar values, or ``{}`` when the metric does not apply.
        """

    @torch.no_grad()
    def compute(self, inp: MetricInput) -> dict[str, float]:
        """Compute the metric with gradients disabled.

        Metrics are diagnostics, never part of the objective, so they always
        run under :func:`torch.no_grad`. Subclasses override :meth:`_compute`.

        Parameters
        ----------
        inp
            The available tensors and state.

        Returns
        -------
        dict of str to float
            Named scalar values, or ``{}`` when the metric does not apply.
        """
        return self._compute(inp)

    def __call__(self, inp: MetricInput) -> dict[str, float]:
        """Compute the metric. Alias for :meth:`compute`."""
        return self.compute(inp)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


@METRICS.register("reconstruction_mse")
class ReconstructionMSE(Metric):
    """Mean squared reconstruction error, per element and summed over width."""

    default_name = "reconstruction_mse"

    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Return elementwise and per-row squared error."""
        if inp.x is None or inp.output is None:
            return {}
        error = (inp.output.reconstruction - inp.x).pow(2)
        return {
            self.name: float(error.mean()),
            f"{self.name}_per_row": float(error.sum(dim=-1).mean()),
        }


@METRICS.register("normalized_reconstruction_error")
class NormalizedReconstructionError(Metric):
    """Reconstruction error normalised by the variance of the input.

    Also known as the fraction of variance unexplained. Unlike raw MSE this is
    comparable across layers, models, and normalisation choices, which is what
    makes it the right headline number for a sweep.
    """

    default_name = "normalized_reconstruction_error"

    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Return the fraction of variance unexplained."""
        if inp.x is None or inp.output is None:
            return {}
        residual = (inp.output.reconstruction - inp.x).pow(2).sum(dim=-1).mean()
        centered = inp.x - inp.x.mean(dim=0, keepdim=True)
        total = centered.pow(2).sum(dim=-1).mean().clamp_min(1e-12)
        return {self.name: float(residual / total)}


@METRICS.register("explained_variance")
class ExplainedVariance(Metric):
    """One minus the fraction of variance unexplained."""

    default_name = "explained_variance"

    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Return the explained-variance ratio."""
        fvu = NormalizedReconstructionError(name="fvu").compute(inp)
        if not fvu:
            return {}
        return {self.name: 1.0 - fvu["fvu"]}


@METRICS.register("cosine_reconstruction")
class CosineReconstruction(Metric):
    """Mean cosine similarity between inputs and their reconstructions.

    Complements MSE: a reconstruction can be well-aligned in direction while
    systematically wrong in magnitude, and only the cosine metric shows that.
    """

    default_name = "cosine_reconstruction"

    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Return the mean input/reconstruction cosine similarity."""
        if inp.x is None or inp.output is None:
            return {}
        similarity = torch.nn.functional.cosine_similarity(
            inp.output.reconstruction.float(), inp.x.float(), dim=-1
        )
        return {self.name: float(similarity.mean())}


@METRICS.register("l0")
class L0Sparsity(Metric):
    """Number of non-zero features per row, mean and quantiles."""

    default_name = "l0"

    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Return mean and median L0."""
        if inp.output is None:
            return {}
        counts = (inp.output.features != 0).float().sum(dim=-1)
        return {
            self.name: float(counts.mean()),
            f"{self.name}_median": float(counts.median()),
        }


@METRICS.register("l1")
class L1Norm(Metric):
    """Mean L1 norm of the feature activations."""

    default_name = "l1"

    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Return the mean feature L1 norm."""
        if inp.output is None:
            return {}
        return {self.name: float(inp.output.features.abs().sum(dim=-1).mean())}


@METRICS.register("dead_feature_fraction")
class DeadFeatureFraction(Metric):
    """Fraction of features that have not fired within the dead-feature window."""

    default_name = "dead_feature_fraction"

    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Return the dead and never-fired fractions."""
        if inp.stats is None:
            return {}
        return {
            self.name: inp.stats.dead_fraction(step=inp.step, window=inp.dead_feature_window),
            "never_fired_fraction": float((inp.stats.firing_count == 0).float().mean()),
        }


@METRICS.register("activation_frequency")
class ActivationFrequency(Metric):
    """Distribution summary of per-feature firing rates.

    Parameters
    ----------
    quantiles
        Quantiles of the log10 firing rate to report. The log scale matters:
        healthy dictionaries span several orders of magnitude in feature
        frequency, and a linear summary hides that entirely.
    name
        Key prefix.
    """

    default_name = "activation_frequency"

    def __init__(
        self,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.quantiles = tuple(quantiles)

    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Return firing-rate quantiles on a log10 scale."""
        if inp.stats is None:
            return {}
        rate = inp.stats.firing_rate()
        alive = rate[rate > 0]
        out = {f"{self.name}_mean": float(rate.mean())}
        if alive.numel():
            log_rate = alive.clamp_min(1e-12).log10()
            quantiles = torch.tensor(self.quantiles, dtype=log_rate.dtype)
            values = torch.quantile(log_rate, quantiles.to(log_rate.device))
            for q, value in zip(self.quantiles, values.tolist(), strict=True):
                out[f"{self.name}_log10_q{int(q * 100)}"] = float(value)
        return out


@METRICS.register("decoder_cosine_similarity")
class DecoderCosineSimilarity(Metric):
    """Pairwise cosine similarity between decoder directions.

    High maximum similarity means the dictionary has learned near-duplicate
    features -- the classic symptom of an over-wide SAE. Computed on a random
    subset because the full Gram matrix is ``O(d_sae^2)``.

    Parameters
    ----------
    sample_size
        Number of decoder rows to sample. ``None`` uses all of them.
    seed
        Seed for the subsampling, so the metric is comparable across steps.
    name
        Key prefix.
    """

    default_name = "decoder_cosine"

    def __init__(
        self,
        sample_size: int | None = 2048,
        *,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.sample_size = sample_size
        self.seed = seed

    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Return max and mean off-diagonal decoder cosine similarity."""
        if inp.sae is None:
            return {}
        weights = inp.sae.W_dec.detach().float()
        n = weights.shape[0]
        if self.sample_size is not None and n > self.sample_size:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
            index = torch.randperm(n, generator=generator)[: self.sample_size]
            weights = weights[index.to(weights.device)]
        unit = weights / weights.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        gram = unit @ unit.T
        gram.fill_diagonal_(-1.0)
        max_per_row = gram.max(dim=-1).values
        return {
            f"{self.name}_max": float(max_per_row.max()),
            f"{self.name}_mean_max": float(max_per_row.mean()),
        }


@METRICS.register("feature_orthogonality")
class FeatureOrthogonality(Metric):
    """How close the dictionary is to an orthogonal basis.

    Parameters
    ----------
    threshold
        Similarity above which a pair counts as collided.
    sample_size
        Number of decoder rows to sample.
    seed
        Seed for the subsampling.
    name
        Key prefix.
    """

    default_name = "orthogonality"

    def __init__(
        self,
        threshold: float = 0.9,
        *,
        sample_size: int | None = 2048,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        super().__init__(name)
        self.threshold = threshold
        self.sample_size = sample_size
        self.seed = seed

    def _compute(self, inp: MetricInput) -> dict[str, float]:
        """Return mean absolute off-diagonal similarity and the collision rate."""
        if inp.sae is None:
            return {}
        weights = inp.sae.W_dec.detach().float()
        n = weights.shape[0]
        if self.sample_size is not None and n > self.sample_size:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
            index = torch.randperm(n, generator=generator)[: self.sample_size]
            weights = weights[index.to(weights.device)]
        unit = weights / weights.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        gram = (unit @ unit.T).abs()
        size = gram.shape[0]
        off_diagonal = gram.sum() - gram.diagonal().sum()
        pairs = max(size * (size - 1), 1)
        collisions = ((gram > self.threshold).sum() - size).clamp_min(0)
        return {
            f"{self.name}_mean_abs_cosine": float(off_diagonal / pairs),
            f"{self.name}_collision_rate": float(collisions / pairs),
        }


def build_metric(spec: Metric | str | Mapping[str, Any]) -> Metric:
    """Build a metric from a configuration value.

    Parameters
    ----------
    spec
        An existing metric, a registered name, or a mapping with a ``"name"``
        key plus constructor arguments.

    Returns
    -------
    Metric
        The constructed metric.
    """
    if isinstance(spec, Metric):
        return spec
    if isinstance(spec, str):
        return METRICS.get(spec)()
    kwargs = dict(spec)
    name = kwargs.pop("metric", None) or kwargs.pop("name", None) or kwargs.pop("type", None)
    if name is None:
        raise ConfigError(f"metric spec {spec!r} needs a 'metric' key")
    return METRICS.get(str(name))(**kwargs)


def default_metrics() -> list[Metric]:
    """Return the standard evaluation metric set.

    Returns
    -------
    list of Metric
        Reconstruction quality, sparsity, and dictionary-health metrics.
    """
    return [
        ReconstructionMSE(),
        NormalizedReconstructionError(),
        ExplainedVariance(),
        CosineReconstruction(),
        L0Sparsity(),
        L1Norm(),
        DeadFeatureFraction(),
        ActivationFrequency(),
        DecoderCosineSimilarity(),
        FeatureOrthogonality(),
    ]
