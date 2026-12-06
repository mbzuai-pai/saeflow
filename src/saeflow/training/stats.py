"""Online feature statistics.

Dead-feature detection, firing rates, and activation moments are all needed
every few hundred steps and would be ruinously expensive to recompute by
re-walking the activation stream. :class:`FeatureStatistics` maintains them
incrementally in ``O(d_sae)`` memory, updated once per optimizer step from
tensors the training step already produced.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn

from saeflow._internal.device import accumulator_dtype
from saeflow._internal.logging_utils import get_logger

__all__ = ["FeatureStatistics", "accumulator_dtype"]

_log = get_logger(__name__)


class FeatureStatistics(nn.Module):
    """Running per-feature activation statistics.

    Parameters
    ----------
    d_sae
        Number of features tracked.
    device
        Device the counters live on. Defaults to CPU; the counters are moved
        automatically on the first :meth:`update`.

    Attributes
    ----------
    firing_count
        Number of rows in which each feature was non-zero.
    activation_sum
        Sum of activation values, over firing events only.
    activation_sq_sum
        Sum of squared activation values, over firing events only.
    last_active_step
        Most recent optimizer step at which each feature fired; ``-1`` for
        features that have never fired.
    num_rows
        Total rows seen.
    num_updates
        Total calls to :meth:`update`.

    Examples
    --------
    >>> import torch
    >>> stats = FeatureStatistics(4)
    >>> stats.update(torch.tensor([[1.0, 0.0, 2.0, 0.0]]), step=0)
    >>> stats.firing_rate().tolist()
    [1.0, 0.0, 1.0, 0.0]
    """

    firing_count: Tensor
    activation_sum: Tensor
    activation_sq_sum: Tensor
    last_active_step: Tensor
    num_rows: Tensor
    num_updates: Tensor
    nonfinite_count: Tensor

    def __init__(self, d_sae: int, *, device: torch.device | str | None = None) -> None:
        super().__init__()
        self.d_sae = int(d_sae)
        kwargs: dict[str, Any] = {} if device is None else {"device": device}
        accumulate = accumulator_dtype(device)
        self.register_buffer("firing_count", torch.zeros(d_sae, dtype=torch.long, **kwargs))
        self.register_buffer("activation_sum", torch.zeros(d_sae, dtype=accumulate, **kwargs))
        self.register_buffer("activation_sq_sum", torch.zeros(d_sae, dtype=accumulate, **kwargs))
        self.register_buffer(
            "last_active_step", torch.full((d_sae,), -1, dtype=torch.long, **kwargs)
        )
        self.register_buffer("num_rows", torch.zeros((), dtype=torch.long, **kwargs))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long, **kwargs))
        self.register_buffer("nonfinite_count", torch.zeros((), dtype=torch.long, **kwargs))
        self._warned_nonfinite = False

    @torch.no_grad()
    def update(self, features: Tensor, *, step: int) -> None:
        """Fold one batch of feature activations into the running counters.

        Parameters
        ----------
        features
            Post-nonlinearity activations of shape ``(n_rows, d_sae)``.
        step
            Current optimizer step, recorded for dead-feature detection.
        """
        if features.device != self.firing_count.device:
            self.to(features.device)
        detached = features.detach()
        # NaN is not zero, so it would count as a firing, and it poisons every
        # sum it enters -- permanently, since these are cumulative. Dead-feature
        # detection, the auxiliary loss, and resampling all read these counters,
        # so one bad row would silently reshape the rest of the run.
        #
        # Masked branchlessly rather than behind `if not finite.all()`: the test
        # is a host synchronisation on every step, on the hot path, to skip work
        # that is two elementwise kernels. The count is reported by summary(),
        # which is read on the logging cadence rather than every step.
        finite = torch.isfinite(detached)
        self.nonfinite_count += (~finite).sum()
        detached = torch.where(finite, detached, torch.zeros((), device=detached.device))
        active = finite & (detached != 0)
        counts = active.sum(dim=0)
        magnitudes = detached.to(self.activation_sum.dtype)

        self.firing_count += counts.long()
        self.activation_sum += magnitudes.sum(dim=0)
        self.activation_sq_sum += magnitudes.pow(2).sum(dim=0)
        self.last_active_step = torch.where(
            counts > 0,
            torch.full_like(self.last_active_step, step),
            self.last_active_step,
        )
        self.num_rows += detached.shape[0]
        self.num_updates += 1

    @torch.no_grad()
    def reduced(self, group: Any = None) -> FeatureStatistics:
        """Return a copy holding the statistics summed across ranks.

        Feature statistics computed on one rank describe only that rank's slice
        of the stream, and a feature that is dead locally may be alive
        elsewhere. Dead-feature detection therefore has to look at the global
        counters.

        The reduction deliberately returns a *copy*: reducing in place would
        make each rank's counters global, and the next reduction would then sum
        those global values again, inflating every count by the world size.

        Parameters
        ----------
        group
            Optional process group; defaults to the global group.

        Returns
        -------
        FeatureStatistics
            Globally summed statistics, or ``self`` when not distributed.

        Warning
        -------
        This is a **collective** call. Every rank must reach it the same number
        of times, so never guard it with a rank check.
        """
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return self
        # gloo cannot reduce on MPS and refuses to fall back, so anything that
        # is not a CUDA tensor is staged through CPU.
        origin = self.firing_count.device
        transport = origin if origin.type == "cuda" else torch.device("cpu")
        clone = FeatureStatistics(self.d_sae, device=transport)
        clone.load_state_dict({k: v.to(transport).clone() for k, v in self.state_dict().items()})
        for buffer in (
            clone.firing_count,
            clone.activation_sum,
            clone.activation_sq_sum,
            clone.num_rows,
        ):
            dist.all_reduce(buffer, op=dist.ReduceOp.SUM, group=group)
        dist.all_reduce(clone.last_active_step, op=dist.ReduceOp.MAX, group=group)
        return clone.to(origin) if transport != origin else clone

    # -- derived quantities ------------------------------------------------

    def firing_rate(self) -> Tensor:
        """Fraction of rows in which each feature fired, shape ``(d_sae,)``."""
        total = self.num_rows.clamp_min(1)
        return self.firing_count.to(self.activation_sum.dtype).div(total).float()

    def mean_activation(self) -> Tensor:
        """Mean activation value over firing events, shape ``(d_sae,)``."""
        return self.activation_sum.div(self.firing_count.clamp_min(1)).float()

    def activation_variance(self) -> Tensor:
        """Variance of activation values over firing events, shape ``(d_sae,)``."""
        count = self.firing_count.clamp_min(1)
        mean = self.activation_sum / count
        return (self.activation_sq_sum / count - mean.pow(2)).clamp_min(0).float()

    def dead_mask(self, *, step: int, window: int = 10_000) -> Tensor:
        """Return a mask of features that have not fired recently.

        Parameters
        ----------
        step
            Current optimizer step.
        window
            Number of steps of inactivity after which a feature counts as dead.

        Returns
        -------
        torch.Tensor
            Boolean tensor of shape ``(d_sae,)``.
        """
        return (step - self.last_active_step) > window

    def dead_fraction(self, *, step: int, window: int = 10_000) -> float:
        """Fraction of features considered dead. See :meth:`dead_mask`."""
        return float(self.dead_mask(step=step, window=window).float().mean())

    def summary(self, *, step: int, window: int = 10_000) -> dict[str, float]:
        """Return the headline statistics as a flat dict.

        Parameters
        ----------
        step
            Current optimizer step.
        window
            Dead-feature window, in steps.

        Returns
        -------
        dict of str to float
            Firing-rate quantiles, dead fraction, and row counts.
        """
        nonfinite = float(self.nonfinite_count)
        if nonfinite and not self._warned_nonfinite:
            self._warned_nonfinite = True
            _log.warning(
                "%.0f non-finite activation(s) reached the feature statistics and were "
                "excluded from the counters; the run has probably diverged",
                nonfinite,
            )
        rate = self.firing_rate()
        alive = rate[rate > 0]
        log_rate = alive.clamp_min(1e-12).log10() if alive.numel() else torch.zeros(1)
        return {
            "features/dead_fraction": self.dead_fraction(step=step, window=window),
            "features/never_fired_fraction": float((self.firing_count == 0).float().mean()),
            "features/firing_rate_mean": float(rate.mean()),
            "features/firing_rate_median": float(rate.median()),
            "features/log10_firing_rate_mean": float(log_rate.mean()),
            "features/rows_seen": float(self.num_rows),
            "features/nonfinite_excluded": nonfinite,
        }

    @torch.no_grad()
    def reset(self) -> None:
        """Zero every counter."""
        self.firing_count.zero_()
        self.activation_sum.zero_()
        self.activation_sq_sum.zero_()
        self.last_active_step.fill_(-1)
        self.num_rows.zero_()
        self.num_updates.zero_()
        self.nonfinite_count.zero_()

    def extra_repr(self) -> str:
        """Return the key attributes for ``repr``."""
        return f"d_sae={self.d_sae}, rows={int(self.num_rows)}"
