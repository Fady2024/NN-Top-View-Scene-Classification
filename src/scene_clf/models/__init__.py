"""Central model registry for the team.

Every member adds their architecture file in ``src/scene_clf/models/``
and registers it in ``MODEL_REGISTRY`` below so all shared pipelines
(train, evaluate/export, ensemble) work out of the box:
  - Member 1: simple_cnn, vgg_style (baseline from-scratch CNNs)
  - Member 2: (register ResNet-style from-scratch CNN here)
  - Member 3: (register Vision Transformer from-scratch here)
  - Member 4: (register Multi-scale / MobileNet-style CNN here)
  - Member 5: (register Pretrained transfer-learning model here)
"""

from __future__ import annotations

from typing import Callable, Dict

from ..config import ModelConfig
from .base import ImageClassifier
from .simple_cnn import SimpleCNN
from .vgg_style import VGGStyleCNN


def _build_scratch(cls):
    def builder(cfg: ModelConfig) -> ImageClassifier:
        return cls(
            num_classes=cfg.num_classes,
            base_channels=cfg.base_channels,
            dropout=cfg.dropout,
        )

    return builder


MODEL_REGISTRY: Dict[str, Callable[[ModelConfig], ImageClassifier]] = {
    "simple_cnn": _build_scratch(SimpleCNN),
    "vgg_style": _build_scratch(VGGStyleCNN),
}


def build_model(cfg: ModelConfig) -> ImageClassifier:
    if cfg.name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model {cfg.name!r}. Registered models: {available}")
    return MODEL_REGISTRY[cfg.name](cfg)
