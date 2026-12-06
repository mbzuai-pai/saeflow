"""The SAE trainer.

:class:`SAETrainer` is an :class:`~saeflow.activation.consumer.ActivationConsumer`
that owns everything specific to one sparse autoencoder: its input transform,
the model, the loss, the optimizer, its feature statistics, and its evaluation
schedule. Two trainers subscribed to the same hook share nothing but the raw
activations, which is what makes it safe to sweep normalisation, dtype,
sparsity, and architecture in a single run of one expensive backbone.

The trainer is responsible for optimization only. It does not know about
distributed routing, checkpoint files, or logging back-ends -- those belong to
the runtime, the checkpoint manager, and the experiment respectively.
"""

from __future__ import annotations

import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from saeflow._internal.device import resolve_dtype
from saeflow._internal.errors import ConfigError, ShapeError, require_supported_version
from saeflow._internal.logging_utils import get_logger
from saeflow._internal.typing import DeviceLike, DTypeLike
from saeflow.activation.batch import ActivationBatch
from saeflow.activation.consumer import BaseActivationConsumer, StreamInfo
from saeflow.activation.transform import ActivationTransform, Flatten, build_transform
from saeflow.distributed.context import DistributedContext
from saeflow.evaluation.evaluator import (
    EvalContext,
    EvalHoldout,
    EvaluationReport,
    EvaluationSuite,
    Evaluator,
    build_evaluator,
)
from saeflow.sae.base import SAE, SAEOutput
from saeflow.training.buffer import ActivationBuffer
from saeflow.training.loss import Loss, LossContext, build_loss, default_loss_for
from saeflow.training.optim import build_optimizer
from saeflow.training.schedule import Schedule, build_schedule
from saeflow.training.state import TrainerState
from saeflow.training.stats import FeatureStatistics

__all__ = ["SAETrainer", "TrainStepResult"]

_log = get_logger(__name__)

#: Bumped when the trainer checkpoint payload layout changes incompatibly.
TRAINER_FORMAT_VERSION = 1


@dataclass(slots=True)
class TrainStepResult:
    """What one optimizer step produced.

    Parameters
    ----------
    step
        The step index *after* the update.
    rows
        Rows in the microbatch.
    loss
        Total loss value.
    metrics
        Loss terms, learning rate, gradient norm, and sparsity diagnostics.
    seconds
        Wall-clock duration of the step.
    """

    step: int
    rows: int
    loss: float
    metrics: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0


class SAETrainer(BaseActivationConsumer):
    """Train one sparse autoencoder from a stream of activations.

    Parameters
    ----------
    name
        Unique identifier. Used to namespace metrics, checkpoints, and logs, so
        make it descriptive (``"topk64_layer12"`` rather than ``"sae1"``).
    hook_name
        The activation stream to subscribe to.
    sae
        The autoencoder to train.
    loss
        Loss specification. ``None`` selects
        :func:`~saeflow.training.loss.default_loss_for`.
    transform
        Input transform specification, applied to every incoming batch before
        buffering. ``None`` selects :class:`~saeflow.activation.transform.Flatten`.
    batch_size
        Rows per optimizer step.
    buffer_capacity
        Rows held in the shuffle buffer. Defaults to ``batch_size * 8``.
    shuffle_buffer
        Shuffle rows before training on them, decorrelating tokens from the
        same sequence.
    buffer_seed
        Seed for the shuffle buffer.
    optimizer
        Optimizer name, spec mapping, or an existing optimizer.
    lr
        Peak learning rate.
    lr_schedule
        Learning-rate schedule. ``None`` keeps ``lr`` constant.
    grad_clip
        Global gradient-norm clip. ``None`` disables clipping.
    dead_feature_window
        Steps of inactivity after which a feature counts as dead.
    dead_check_every
        How often to recompute the dead-feature mask. Recomputing every step
        would cost a ``d_sae`` reduction per step for no benefit.
    resample_dead_every
        Re-initialise dead features every N steps. ``None`` disables
        resampling, which is the right default for top-k autoencoders since
        their auxiliary loss already revives dead features.
    evaluators
        Evaluators to run on this trainer's schedule.
    holdout
        Reservoir of recent activations used by metric evaluators. ``None``
        builds a default one; ``False`` disables holdout capture.
    device
        Device to train on. ``None`` keeps the SAE where it is.
    dtype
        Dtype activations are cast to before entering the SAE. ``None`` uses
        the SAE's parameter dtype.
    distributed
        Context used to average gradients across ranks. ``None`` trains
        locally.
    log_every
        How often :attr:`last_metrics` is refreshed with the full diagnostic
        set rather than the cheap subset.

    Examples
    --------
    >>> import torch
    >>> from saeflow.sae import TopKSAE
    >>> trainer = SAETrainer("topk", "resid", TopKSAE(8, 32, k=4), batch_size=4)
    >>> trainer.hook_names
    ('resid',)
    """

    def __init__(
        self,
        name: str,
        hook_name: str,
        sae: SAE,
        *,
        loss: Loss | str | Mapping[str, Any] | Sequence[Any] | None = None,
        transform: ActivationTransform | str | Mapping[str, Any] | Sequence[Any] | None = None,
        batch_size: int = 4096,
        buffer_capacity: int | None = None,
        shuffle_buffer: bool = True,
        buffer_seed: int = 0,
        optimizer: str | Mapping[str, Any] | torch.optim.Optimizer = "adam",
        lr: float = 3e-4,
        lr_schedule: Schedule | float | Mapping[str, Any] | None = None,
        grad_clip: float | None = 1.0,
        dead_feature_window: int = 10_000,
        dead_check_every: int = 100,
        resample_dead_every: int | None = None,
        evaluators: Sequence[Evaluator | str | Mapping[str, Any]] = (),
        holdout: EvalHoldout | bool | None = None,
        device: DeviceLike | None = None,
        dtype: DTypeLike | None = None,
        distributed: DistributedContext | None = None,
        log_every: int = 100,
    ) -> None:
        super().__init__(name, [hook_name])
        self.hook_name = hook_name
        self.distributed = distributed or DistributedContext.single_process()

        self.sae = sae.to(device) if device is not None else sae
        self.device = next(self.sae.parameters()).device
        self.dtype = self.sae.W_dec.dtype if dtype is None else resolve_dtype(dtype)

        built = build_transform(transform) if transform is not None else Flatten()
        self.transform: ActivationTransform = built.to(self.device)
        self.loss = (build_loss(loss) if loss is not None else default_loss_for(sae)).to(
            self.device
        )

        self.buffer = ActivationBuffer(
            batch_size,
            capacity=buffer_capacity,
            shuffle=shuffle_buffer,
            seed=buffer_seed,
        )
        self.optimizer = build_optimizer(self.sae, optimizer, lr=lr)
        self.lr = lr
        self.lr_schedule = build_schedule(lr_schedule) if lr_schedule is not None else None
        self.grad_clip = grad_clip

        self.stats = FeatureStatistics(sae.d_sae, device=self.device)
        self.state = TrainerState()
        self.dead_feature_window = dead_feature_window
        self.dead_check_every = max(1, dead_check_every)
        self.resample_dead_every = resample_dead_every
        self._dead_mask: Tensor | None = None
        self._dead_count: int | None = None

        if holdout is False:
            self.holdout: EvalHoldout | None = None
        elif holdout is None or holdout is True:
            self.holdout = EvalHoldout(capacity=8 * batch_size, every=max(1, log_every))
        else:
            self.holdout = holdout

        self.evaluation = EvaluationSuite([build_evaluator(e) for e in evaluators])
        self.log_every = max(1, log_every)
        self.last_metrics: dict[str, float] = {}
        self.last_reports: list[EvaluationReport] = []
        self._backbone: Any = None

        # Every rank must start from identical weights, or gradient averaging
        # optimises a model that exists on no rank in particular.
        self.distributed.broadcast_module_(self.sae)
        self._warn_if_not_replication_equivalent()

    def _warn_if_not_replication_equivalent(self) -> None:
        """Say so when ``W`` replicas at batch ``B`` will not match one at ``W*B``.

        Gradient averaging reproduces the larger batch only for computations
        that treat rows independently. Two things break that, and both are easy
        to reach by accident -- the auxiliary term is on by default for TopK --
        so the run says which one applies rather than quietly training something
        other than what the config describes.
        """
        if not self.distributed.is_distributed:
            return
        reasons: list[str] = []
        if self.sae.selection_is_batch_global:
            reasons.append(
                f"{type(self.sae).__name__} selects its sparsity across the batch, so each "
                "replica competes only against its own rows"
            )
        if getattr(self.loss, "is_batch_global", False):
            reasons.append(
                "the loss divides by a batch aggregate (a normalised auxiliary term or "
                "normalized_mse), so each replica normalises by its own shard"
            )
        if not reasons:
            return
        _log.warning(
            "trainer %r is not equivalent to a single rank at batch %d: %s. %d ranks at "
            "batch %d will train something slightly different. Read the numbers as a "
            "%d-rank result, or switch to a per-row architecture and a row-separable loss "
            "(reconstruction sum_mse with auxiliary normalize=False).",
            self.name,
            self.distributed.world_size * self.buffer.batch_size,
            "; ".join(reasons),
            self.distributed.world_size,
            self.buffer.batch_size,
            self.distributed.world_size,
        )

    # -- properties --------------------------------------------------------

    @property
    def step(self) -> int:
        """Optimizer steps completed."""
        return self.state.step

    @property
    def batch_size(self) -> int:
        """Rows per optimizer step."""
        return self.buffer.batch_size

    def current_lr(self) -> float:
        """Return the learning rate for the current step."""
        return self.lr if self.lr_schedule is None else self.lr_schedule.value(self.state.step)

    # -- consumer contract -------------------------------------------------

    def on_stream_start(self, info: StreamInfo) -> None:
        """Validate that the stream's width matches the SAE."""
        width = info.d_model.get(self.hook_name)
        if width is not None and self.transform_preserves_width() and width != self.sae.d_model:
            raise ConfigError(
                f"trainer {self.name!r}: hook {self.hook_name!r} produces width {width} but the "
                f"SAE expects {self.sae.d_model}"
            )

    def transform_preserves_width(self) -> bool:
        """Whether the configured transform leaves ``d_model`` unchanged.

        Returns
        -------
        bool
            ``True`` for the built-in transforms, which only reshape, select,
            cast, and rescale. Custom transforms that change width should
            override this on a subclass to suppress the start-up width check.
        """
        return True

    def consume(self, batch: ActivationBatch) -> None:
        """Transform, buffer, and train on one activation batch.

        Parameters
        ----------
        batch
            The incoming batch. Treated as read-only.
        """
        self.state.batches_consumed += 1
        transformed = self.transform(batch)
        rows = transformed.values if transformed.is_flat else transformed.flatten().values
        if rows.shape[-1] != self.sae.d_model:
            raise ShapeError(
                f"trainer {self.name!r}: transform produced width {rows.shape[-1]}, but the SAE "
                f"expects {self.sae.d_model}"
            )
        rows = rows.to(device=self.device, dtype=self.dtype)
        self.state.rows_consumed += int(rows.shape[0])
        self.buffer.extend(rows)
        for _ in range(self._agreed_step_count()):
            microbatch = self.buffer.pop()
            if microbatch is None:  # pragma: no cover - the count is a lower bound
                break
            self.train_step(microbatch)

    def _agreed_step_count(self) -> int:
        """How many optimizer steps to take now, agreed across replicas.

        :meth:`train_step` averages gradients, which is collective, and nothing
        else couples the ranks' step counts. A transform that drops rows --
        :class:`~saeflow.SelectValidTokens` on ragged padding is the ordinary
        case -- releases a different number of microbatches on each rank, and
        the ranks that ran out sit in the next all-reduce while the others keep
        stepping, until the collective times out an hour later.

        Taking the minimum keeps the replicas in lockstep. The surplus rows are
        not dropped: they stay in the buffer and are trained on as soon as every
        replica can match them.
        """
        local = self.buffer.available_batches
        if not self.distributed.is_distributed or not self.transform.selects_rows:
            return local
        return int(
            self.distributed.all_reduce_scalars(
                {"n": float(local)}, op="min", group=self.distributed.control_group()
            )["n"]
        )

    def on_stream_end(self) -> None:
        """Run end-of-training evaluation. Buffered partial rows are dropped."""
        if self.state.step == 0 and self.state.rows_consumed > 0:
            _log.warning(
                "trainer %r took no optimizer steps: it saw %d row(s) but needs %d before the "
                "buffer releases a block. Lower batch_size/buffer_capacity, run more steps, or "
                "set shuffle_buffer=False.",
                self.name,
                self.state.rows_consumed,
                self.buffer.release_threshold,
            )
        self._warn_about_schedules_that_never_came_due()
        if reports := self.evaluate(final=True):
            self.last_reports = reports

    def _warn_about_schedules_that_never_came_due(self) -> None:
        """Name evaluators whose cadence the run never reached.

        ``every`` counts *optimizer* steps while ``runtime.max_steps`` counts
        *producer* steps, and the ratio depends on the batch geometry, so
        ``every: 500`` on a run that takes 56 optimizer steps is an easy mistake
        -- both shipped example configs had it. The end-of-run evaluation still
        fires, so the metrics appear once and the periodic series the config
        asked for silently does not.
        """
        missed = [
            item.name
            for item in self.evaluation.evaluators
            if item.name not in self.evaluation.ran and getattr(item, "every", None)
        ]
        if missed:
            _log.warning(
                "trainer %r: evaluator(s) %s never came due -- the run took %d optimizer "
                "step(s), and 'every' counts optimizer steps, not the producer steps "
                "runtime.max_steps sets. Lower 'every', or run longer.",
                self.name,
                missed,
                self.state.step,
            )

    # -- optimization ------------------------------------------------------

    def global_stats(self) -> FeatureStatistics:
        """Return feature statistics summed across every rank.

        Returns
        -------
        FeatureStatistics
            This trainer's own statistics in a single-process run, and a
            reduced copy when distributed. The local counters are never
            mutated, so repeated calls stay correct.

        Warning
        -------
        This is a **collective** call when the trainer is distributed. Every
        rank hosting this trainer must reach it the same number of times;
        calling it under ``if rank == 0`` deadlocks the ranks that did not.
        """
        return self.stats.reduced() if self.distributed.is_distributed else self.stats

    def _refresh_dead_mask(self) -> None:
        if self.state.step % self.dead_check_every != 0 and self._dead_mask is not None:
            return
        self._dead_mask = self.global_stats().dead_mask(
            step=self.state.step, window=self.dead_feature_window
        )
        # Read the population once, here, rather than once per step inside the
        # auxiliary loss: it is a host synchronisation either way.
        self._dead_count = int(self._dead_mask.sum())

    def train_step(self, x: Tensor) -> TrainStepResult:
        """Run one optimizer step on a microbatch of activation rows.

        Parameters
        ----------
        x
            Row matrix of shape ``(batch_size, d_model)``.

        Returns
        -------
        TrainStepResult
            Loss value and diagnostics for the step.
        """
        start = time.perf_counter()
        self.sae.train()
        self._refresh_dead_mask()

        lr = self.current_lr()
        if self.lr_schedule is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = lr

        output: SAEOutput = self.sae(x)
        ctx = LossContext(
            step=self.state.step,
            sae=self.sae,
            dead_features=self._dead_mask,
            dead_count=self._dead_count,
        )
        loss_output = self.loss(x, output, ctx)

        self.optimizer.zero_grad(set_to_none=True)
        if not loss_output.total.requires_grad:
            raise ConfigError(
                f"trainer {self.name!r}: the configured loss has no differentiable term, so "
                f"there is nothing to descend. Its total is {float(loss_output.total)} with "
                f"term(s) {sorted(loss_output.terms) or 'none'}. The usual cause is naming an "
                "auxiliary term on its own: 'auxk' and 'sparsity' are corrections to a "
                "reconstruction loss, not losses. Compose them -- "
                "{'name': 'composite', 'terms': [{'name': 'reconstruction'}, "
                "{'name': 'auxk', 'coefficient': 0.03125}]}."
            )
        loss_output.total.backward()

        # Average before projecting and clipping: the reduced gradient must be
        # the one a single-process run of the same global batch would see.
        self.distributed.average_gradients_(self.sae)
        self.distributed.average_buffers_(self.sae)
        self.sae.remove_parallel_decoder_grad_()
        grad_norm = (
            torch.nn.utils.clip_grad_norm_(self.sae.parameters(), self.grad_clip)
            if self.grad_clip is not None
            else x.new_zeros(())
        )
        self.optimizer.step()
        self.sae.normalize_decoder_()

        with torch.no_grad():
            self.stats.update(output.features, step=self.state.step)
        if self.holdout is not None:
            self.holdout.maybe_capture(x, step=self.state.step)

        rows = int(x.shape[0])
        self.state.step += 1
        self.state.rows_trained += rows
        elapsed = time.perf_counter() - start
        self.state.wall_seconds += elapsed

        # One transfer for every scalar the step produced. Reading them one at a
        # time -- the gradient norm, L0, the loss, each loss term -- stalls the
        # pipeline once per read, and with several autoencoders per backbone pass
        # those stalls add up to the overlap the async runtime exists to create.
        with torch.no_grad():
            metrics = loss_output.as_scalars({"grad_norm": grad_norm, "l0": output.l0})
        metrics["lr"] = lr
        if self.state.step % self.log_every == 0:
            metrics.update(
                self.global_stats().summary(step=self.state.step, window=self.dead_feature_window)
            )
            metrics.update(self.state.summary())
        self.last_metrics = metrics

        self._maybe_resample_dead()
        # Keep the previous results when nothing was due. evaluate() returns
        # one report per evaluator that *ran*, so assigning it unconditionally
        # wipes the metrics on every step between evaluations -- and whether a
        # log emission then carries explained_variance comes down to whether its
        # cadence happens to coincide with the evaluator's. Over a 5,000-step
        # cluster run with log_every=100 and every=500, the two never aligned
        # and the file recorded no evaluation metrics at all.
        if reports := self.evaluate():
            self.last_reports = reports
        return TrainStepResult(
            step=self.state.step,
            rows=rows,
            loss=metrics["loss"],
            metrics=metrics,
            seconds=elapsed,
        )

    def _maybe_resample_dead(self) -> None:
        if not self.resample_dead_every or self.state.step % self.resample_dead_every != 0:
            return
        mask = self.global_stats().dead_mask(step=self.state.step, window=self.dead_feature_window)
        # Every replica must draw the *same* replacement rows. The global RNG is
        # deliberately seeded per rank, so a draw from it would leave each replica
        # holding a different dictionary while gradient averaging carried on as if
        # they matched. This generator depends only on the trainer name and the
        # step, both of which every replica agrees on.
        generator = torch.Generator().manual_seed(
            (zlib.crc32(self.name.encode()) + self.state.step) % (2**31)
        )
        reset = self.sae.reset_features_(mask, generator=generator)
        if reset:
            # Momentum from the dead feature's previous life would immediately
            # undo the reset, so clear its optimizer state too.
            self._clear_optimizer_state(mask)
            self.last_metrics["resampled_features"] = float(reset)
            _log.info(
                "trainer %r resampled %d dead features at step %d",
                self.name,
                reset,
                self.state.step,
            )

    @torch.no_grad()
    def _clear_optimizer_state(self, mask: Tensor) -> None:
        index = mask.nonzero(as_tuple=True)[0]
        if index.numel() == 0:
            return
        for param, axis in ((self.sae.W_dec, 0), (self.sae.W_enc, 1), (self.sae.b_enc, 0)):
            state = self.optimizer.state.get(param)
            if not state:
                continue
            for key in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
                buffer = state.get(key)
                if buffer is None:
                    continue
                if axis == 0:
                    buffer[index] = 0.0
                else:
                    buffer[:, index] = 0.0

    # -- evaluation --------------------------------------------------------

    def attach_backbone(self, backbone: Any) -> None:
        """Give evaluators read-only access to the backbone.

        Parameters
        ----------
        backbone
            The backbone adapter, or ``None`` to detach.
        """
        self._backbone = backbone

    def eval_context(self, *, batch_size: int | None = None) -> EvalContext:
        """Build the context handed to evaluators.

        Parameters
        ----------
        batch_size
            Rows per evaluation batch. Defaults to the training batch size.

        Returns
        -------
        EvalContext
            A context describing the current state of this trainer.
        """
        batches = (
            self.holdout.batches(batch_size or self.batch_size) if self.holdout is not None else []
        )
        return EvalContext(
            sae=self.sae,
            step=self.state.step,
            name=self.name,
            hook_name=self.hook_name,
            batches=batches,
            stats=self.global_stats(),
            device=self.device,
            trainer=self,
            backbone=self._backbone,
            transform=self.transform,
            dead_feature_window=self.dead_feature_window,
        )

    def evaluate(self, *, final: bool = False, force: bool = False) -> list[EvaluationReport]:
        """Run the due evaluators.

        Parameters
        ----------
        final
            Whether this is the end-of-training call.
        force
            Run every evaluator regardless of its schedule.

        Returns
        -------
        list of EvaluationReport
            One report per evaluator that ran.
        """
        if not len(self.evaluation) or not (force or final or self.evaluation.due(self.state.step)):
            return []
        return self.evaluation.run(self.eval_context(), final=final, force=force)

    def metrics(self, *, include_reports: bool = True) -> dict[str, float]:
        """Return the latest metrics, namespaced by trainer name.

        Parameters
        ----------
        include_reports
            Merge metrics from the most recent evaluation reports.

        Returns
        -------
        dict of str to float
            Metrics prefixed with ``"{name}/"``.
        """
        out = {f"{self.name}/{k}": v for k, v in self.last_metrics.items()}
        if include_reports:
            for report in self.last_reports:
                for key, value in report.metrics.items():
                    out[f"{self.name}/{report.name}/{key}"] = value
        return out

    # -- serialisation -----------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Return everything needed to resume this trainer exactly.

        Returns
        -------
        dict
            Model, optimizer, transform, statistics, buffer, and counters.
        """
        return {
            "format_version": TRAINER_FORMAT_VERSION,
            "name": self.name,
            "hook_name": self.hook_name,
            "sae_config": self.sae.get_config(),
            "sae": self.sae.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "transform": self.transform.state_dict(),
            "stats": self.stats.state_dict(),
            "buffer": self.buffer.state_dict(),
            "state": self.state.state_dict(),
            # The dead-feature mask is refreshed only every dead_check_every
            # steps, so a resumed run cannot recompute the mask the original
            # run was still using. Carry the cached value across.
            "dead_mask": None if self._dead_mask is None else self._dead_mask.cpu(),
        }

    def load_state_dict(self, state: Mapping[str, Any], *, strict: bool = True) -> None:
        """Restore a snapshot produced by :meth:`state_dict`.

        Parameters
        ----------
        state
            The snapshot.
        strict
            Require the SAE architecture in the snapshot to match this
            trainer's.

        Raises
        ------
        ConfigError
            If ``strict`` and the saved SAE configuration differs.
        """
        require_supported_version(
            int(state.get("format_version", 0)),
            TRAINER_FORMAT_VERSION,
            what="trainer checkpoint",
            source=f"trainer {self.name!r}",
        )
        saved_config = dict(state.get("sae_config", {}))
        if strict and saved_config and saved_config != self.sae.get_config():
            raise ConfigError(
                f"trainer {self.name!r}: checkpoint SAE config {saved_config} does not match "
                f"the configured {self.sae.get_config()}"
            )
        self.sae.load_state_dict(state["sae"])
        self.optimizer.load_state_dict(state["optimizer"])
        if "transform" in state:
            self.transform.load_state_dict(state["transform"])
        if "stats" in state:
            self.stats.load_state_dict(state["stats"])
        if "buffer" in state:
            self.buffer.load_state_dict(state["buffer"])
        if "state" in state:
            self.state.load_state_dict(state["state"])
        cached = state.get("dead_mask")
        self._dead_mask = None if cached is None else cached.to(self.device)

    def __repr__(self) -> str:
        return (
            f"SAETrainer(name={self.name!r}, hook={self.hook_name!r}, "
            f"sae={type(self.sae).__name__}(d_model={self.sae.d_model}, d_sae={self.sae.d_sae}), "
            f"batch_size={self.batch_size}, step={self.state.step})"
        )
