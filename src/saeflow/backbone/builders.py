"""Build backbone adapters from configuration."""

from __future__ import annotations

from typing import Any

from torch import nn

from saeflow._internal.device import resolve_dtype
from saeflow._internal.errors import ConfigError
from saeflow.activation.batch import HookPoint
from saeflow.backbone.base import BackboneAdapter
from saeflow.backbone.dit import DiTBackbone
from saeflow.backbone.generic import GenericBackbone
from saeflow.backbone.language import BidirectionalLMBackbone, CausalLMBackbone
from saeflow.backbone.zoo import _pipeline_backbone
from saeflow.config.schema import BackboneConfig

__all__ = ["build_backbone"]


def build_backbone(
    config: BackboneConfig,
    *,
    model: nn.Module | BackboneAdapter | None = None,
) -> BackboneAdapter:
    """Construct the backbone adapter described by ``config``.

    Parameters
    ----------
    config
        The backbone section of a run configuration.
    model
        An already-built adapter (returned unchanged), a raw ``nn.Module`` to
        wrap, or -- for ``type="pipeline"`` -- a callable pipeline. Required for
        ``type="generic"``.

    Returns
    -------
    BackboneAdapter
        The constructed adapter.

    Raises
    ------
    ConfigError
        If the type is unknown or a required argument is missing.
    """
    if isinstance(model, BackboneAdapter) and not isinstance(model, nn.Module):
        return model
    if isinstance(model, BackboneAdapter) and hasattr(model, "hook_points"):
        return model

    kind = config.type.lower()
    hook_points = [HookPoint.parse(h) for h in config.hook_points] or None
    kwargs: dict[str, Any] = dict(config.kwargs)

    if kind == "generic":
        if not isinstance(model, nn.Module):
            raise ConfigError(
                "backbone.type='generic' requires a torch.nn.Module passed as model=..."
            )
        if hook_points is None:
            raise ConfigError("backbone.type='generic' requires explicit backbone.hook_points")
        return GenericBackbone(
            model,
            hook_points,
            device=config.device,
            dtype=config.dtype,
            **kwargs,
        )

    if kind in ("pipeline", "diffusion"):
        pipeline = model if model is not None else _load_pipeline(config, kwargs)
        module = kwargs.pop("module", None)
        return _pipeline_backbone(
            pipeline,
            layers=config.blocks or config.layers,
            hook_points=hook_points,
            device=config.device,
            dtype=config.dtype,
            **({"module": module} if module else {}),
            **kwargs,
        )

    if kind in ("causal_lm", "causal", "clm"):
        cls: type[CausalLMBackbone] | type[BidirectionalLMBackbone] = CausalLMBackbone
    elif kind in ("bidirectional_lm", "encoder", "mlm"):
        cls = BidirectionalLMBackbone
    elif kind == "dit":
        if isinstance(model, nn.Module):
            return DiTBackbone(
                model,
                hook_points=hook_points,
                blocks=config.blocks if hook_points is None else None,
                device=config.device,
                dtype=config.dtype,
                **kwargs,
            )
        raise ConfigError(
            "backbone.type='dit' requires a torch.nn.Module passed as model=...; loading "
            "diffusion transformers by name is deliberately left to the caller because the "
            "pipeline class varies by model family"
        )
    else:
        raise ConfigError(
            f"unknown backbone type {config.type!r}; built-in types are 'generic', 'causal_lm', "
            "'bidirectional_lm', 'dit', and 'pipeline'"
        )

    if isinstance(model, nn.Module):
        return cls(
            model,
            hook_points=hook_points,
            layers=config.layers if hook_points is None else None,
            device=config.device,
            dtype=config.dtype,
            **kwargs,
        )
    if not config.model:
        raise ConfigError(f"backbone.type={config.type!r} needs backbone.model or a model object")
    return cls.from_pretrained(
        config.model,
        layers=config.layers if hook_points is None else None,
        hook_points=hook_points,
        device=config.device,
        dtype=config.dtype,
        **kwargs,
    )


def _load_pipeline(config: BackboneConfig, kwargs: dict[str, Any]) -> Any:
    """Load a ``diffusers`` pipeline named by ``backbone.model``."""
    if not config.model:
        raise ConfigError(
            "backbone.type='pipeline' needs backbone.model (a Hub id or local path) "
            "or a pipeline object passed as model=..."
        )
    try:
        from diffusers import DiffusionPipeline
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ConfigError(
            "backbone.type='pipeline' requires the 'diffusers' extra: "
            "pip install 'saeflow[diffusers]'"
        ) from exc
    load_kwargs = kwargs.pop("load_kwargs", {})
    if config.dtype is not None:
        load_kwargs.setdefault("dtype", resolve_dtype(config.dtype))
    return DiffusionPipeline.from_pretrained(config.model, **load_kwargs)
