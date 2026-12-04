"""Central model registry for the team."""

from __future__ import annotations

from typing import Callable, Dict

from ..config import ModelConfig
from .base import ImageClassifier
from .simple_cnn import SimpleCNN
from .vgg_style import VGGStyleCNN
from .vit_scratch import ViTScratch
from .mobilenet_se import MobileNetSE


def _build_scratch(cls):
    def builder(cfg: ModelConfig) -> ImageClassifier:
        return cls(
            num_classes=cfg.num_classes,
            base_channels=cfg.base_channels,
            dropout=cfg.dropout,
        )

    return builder


def _build_vit_scratch(cfg: ModelConfig) -> ImageClassifier:
    extra = cfg.extra

    return ViTScratch(
        num_classes=cfg.num_classes,
        image_size=extra.get("image_size", 224),
        patch_size=extra.get("patch_size", 16),
        embedding_dim=extra.get("embedding_dim", 192),
        num_heads=extra.get("num_heads", 4),
        depth=extra.get("depth", 4),
        mlp_dim=extra.get("mlp_dim", 768),
        dropout=cfg.dropout,
    )


def _build_mobilenet_se(cfg: ModelConfig) -> ImageClassifier:
    return MobileNetSE(
        num_classes=cfg.num_classes,
        base_channels=cfg.base_channels,
        dropout=cfg.dropout,
    )

MODEL_REGISTRY: Dict[str, Callable[[ModelConfig], ImageClassifier]] = {
    "simple_cnn": _build_scratch(SimpleCNN),
    "vgg_style": _build_scratch(VGGStyleCNN),
    "vit_scratch": _build_vit_scratch,
    "mobilenet_se": _build_mobilenet_se,
}


def build_model(cfg: ModelConfig) -> ImageClassifier:
    if cfg.name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(
            f"Unknown model {cfg.name!r}. Registered models: {available}"
        )

    return MODEL_REGISTRY[cfg.name](cfg)