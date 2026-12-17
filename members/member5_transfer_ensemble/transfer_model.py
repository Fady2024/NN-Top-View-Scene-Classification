"""Member 5: Pretrained Transfer-Learning Models (Bonus) for Aerial Scene Classification.

Provides a unified ``TransferClassifier`` inheriting ``scene_clf.models.base.ImageClassifier``
with support for ``timm`` backbones (ConvNeXt, Swin Transformer, EfficientNet, ResNet50d, etc.)
and a ``torchvision`` fallback when ``timm`` is unavailable.

The classifier head is named ``self.head`` so ``scene_clf.training.Trainer`` automatically
recognises it during ``freeze_backbone_epochs`` (freezes ``self.backbone`` while keeping
``self.head`` trainable, then unfreezes all layers).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import torch
from torch import nn

# Allow importing the shared package without modifying anything outside member5_transfer_ensemble.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scene_clf.config import ModelConfig
from scene_clf.models import MODEL_REGISTRY
from scene_clf.models.base import ImageClassifier

DEFAULT_BACKBONES: Dict[str, str] = {
    "transfer_convnext": "convnext_small.fb_in22k_ft_in1k",
    "transfer_swin": "swin_small_patch4_window7_224.ms_in22k_ft_in1k",
    "transfer_efficientnet": "tf_efficientnetv2_s.in21k_ft_in1k",
    "transfer_resnet50": "resnet50d",
}


def _build_timm_backbone(
    backbone_name: str,
    pretrained: bool,
    drop_path_rate: float,
) -> tuple[nn.Module, int]:
    import timm

    backbone = timm.create_model(
        backbone_name,
        pretrained=pretrained,
        num_classes=0,
        drop_path_rate=drop_path_rate,
    )
    feat_dim = getattr(backbone, "num_features", None)
    if feat_dim is None:
        raise ValueError(f"Could not infer num_features for timm model {backbone_name!r}")
    return backbone, int(feat_dim)


def _build_torchvision_backbone(backbone_name: str, pretrained: bool) -> tuple[nn.Module, int]:
    from torchvision import models

    name = backbone_name.lower()
    if "convnext" in name:
        weights = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        net = models.convnext_small(weights=weights)
        feat_dim = net.classifier[-1].in_features
        net.classifier = nn.Flatten(1)
        return net, int(feat_dim)
    if "swin" in name:
        weights = models.Swin_S_Weights.DEFAULT if pretrained else None
        net = models.swin_s(weights=weights)
        feat_dim = net.head.in_features
        net.head = nn.Identity()
        return net, int(feat_dim)
    if "efficientnet" in name:
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        net = models.efficientnet_v2_s(weights=weights)
        feat_dim = net.classifier[-1].in_features
        net.classifier = nn.Identity()
        return net, int(feat_dim)

    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    net = models.resnet50(weights=weights)
    feat_dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, int(feat_dim)


class TransferClassifier(ImageClassifier):
    """Pretrained vision backbone paired with a regularised classification head."""

    def __init__(
        self,
        num_classes: int = 11,
        backbone_name: str = "convnext_small.fb_in22k_ft_in1k",
        pretrained: bool = True,
        dropout: float = 0.3,
        drop_path_rate: float = 0.2,
    ) -> None:
        super().__init__(num_classes)
        self.backbone_name = backbone_name

        try:
            self.backbone, feat_dim = _build_timm_backbone(
                backbone_name, pretrained=pretrained, drop_path_rate=drop_path_rate
            )
            self.backend = "timm"
        except Exception:
            self.backbone, feat_dim = _build_torchvision_backbone(
                backbone_name, pretrained=pretrained
            )
            self.backend = "torchvision"

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if features.ndim > 2:
            features = features.mean(dim=tuple(range(2, features.ndim)))
        return self.head(features)


def build_transfer_model(cfg: ModelConfig) -> TransferClassifier:
    """Build a ``TransferClassifier`` from a shared ``ModelConfig``."""
    extra = cfg.extra or {}
    default_backbone = DEFAULT_BACKBONES.get(cfg.name, "convnext_small.fb_in22k_ft_in1k")
    backbone_name = extra.get("backbone_name", default_backbone)
    drop_path_rate = float(extra.get("drop_path_rate", 0.2))
    return TransferClassifier(
        num_classes=cfg.num_classes,
        backbone_name=backbone_name,
        pretrained=cfg.pretrained,
        dropout=cfg.dropout,
        drop_path_rate=drop_path_rate,
    )


def register_transfer_models() -> None:
    """Register Member 5 transfer models in ``MODEL_REGISTRY`` in-memory at runtime."""
    for name in (
        "transfer_backbone",
        "transfer_convnext",
        "transfer_swin",
        "transfer_efficientnet",
        "transfer_resnet50",
    ):
        MODEL_REGISTRY[name] = build_transfer_model
