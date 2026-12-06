"""Tests for Member 4's Inception-style multi-scale CNN."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scene_clf.config import ModelConfig
from scene_clf.models import build_model
from scene_clf.models.multiscale_cnn import InceptionBlock, MultiScaleCNN


def test_registered_default_forward() -> None:
    model = build_model(ModelConfig(name="multiscale_cnn", num_classes=11))
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 11)
    assert model.num_parameters() > 0


def test_small_config_from_extra_and_backward() -> None:
    cfg = ModelConfig(
        name="multiscale_cnn",
        num_classes=11,
        extra={"stem_channels": 16, "stage_channels": [16, 32], "blocks_per_stage": [1, 1]},
    )
    model = build_model(cfg)
    out = model(torch.randn(4, 3, 64, 64))
    assert out.shape == (4, 11)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_inception_block_keeps_resolution_and_sets_channels() -> None:
    block = InceptionBlock(in_ch=16, out_ch=32)
    y = block(torch.randn(2, 16, 14, 14))
    assert y.shape == (2, 32, 14, 14)


def test_inception_block_rejects_channels_not_divisible_by_4() -> None:
    with pytest.raises(ValueError):
        InceptionBlock(in_ch=16, out_ch=30)


def test_se_adds_parameters() -> None:
    with_se = MultiScaleCNN(num_classes=11, stage_channels=(16, 32), blocks_per_stage=(1, 1),
                            stem_channels=16, use_se=True)
    without_se = MultiScaleCNN(num_classes=11, stage_channels=(16, 32), blocks_per_stage=(1, 1),
                                stem_channels=16, use_se=False)
    assert with_se.num_parameters() > without_se.num_parameters()