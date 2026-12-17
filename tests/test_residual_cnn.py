from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scene_clf.config import ModelConfig
from scene_clf.models import build_model
from scene_clf.models.residual_cnn import ResidualBlock


def test_residual_block_projects_skip_when_dimensions_change() -> None:
    block = ResidualBlock(in_channels=8, out_channels=16, stride=2)
    x = torch.randn(2, 8, 32, 32)

    output = block(x)

    assert output.shape == (2, 16, 16, 16)
    assert isinstance(block.skip, nn.Sequential)


def test_residual_block_uses_identity_skip_when_dimensions_match() -> None:
    block = ResidualBlock(in_channels=8, out_channels=8)
    x = torch.randn(2, 8, 16, 16)

    output = block(x)

    assert output.shape == x.shape
    assert isinstance(block.skip, nn.Identity)


def test_registered_residual_model_returns_class_logits() -> None:
    model = build_model(
        ModelConfig(
            name="residual_cnn",
            num_classes=11,
            base_channels=4,
            dropout=0.0,
        )
    )

    logits = model(torch.randn(2, 3, 64, 64))

    assert logits.shape == (2, 11)
