"""Tests for Member 3's from-scratch Vision Transformer."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scene_clf.config import ModelConfig
from scene_clf.models import build_model
from scene_clf.models.vit_scratch import MultiHeadSelfAttention


def test_vit_registered_default_forward() -> None:
    model = build_model(ModelConfig(name="vit_scratch", num_classes=11))
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 11)
    assert model.num_parameters() > 0


def test_vit_small_config_from_extra() -> None:
    cfg = ModelConfig(
        name="vit_scratch",
        num_classes=11,
        extra={
            "image_size": 64,
            "patch_size": 8,
            "embedding_dim": 64,
            "num_heads": 4,
            "depth": 2,
            "mlp_dim": 128,
        },
    )
    model = build_model(cfg)
    assert model(torch.randn(3, 3, 64, 64)).shape == (3, 11)


def test_attention_preserves_shape_and_is_differentiable() -> None:
    attn = MultiHeadSelfAttention(embedding_dim=32, num_heads=4)
    x = torch.randn(2, 10, 32, requires_grad=True)
    y = attn(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None