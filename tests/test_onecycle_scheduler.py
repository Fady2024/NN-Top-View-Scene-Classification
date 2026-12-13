from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scene_clf.config import TrainConfig
from scene_clf.training.trainer import build_scheduler


def test_onecycle_scheduler_uses_total_training_steps() -> None:
    cfg = TrainConfig(scheduler="onecycle", epochs=4, lr=0.01)
    optimizer = torch.optim.AdamW(nn.Linear(2, 1).parameters(), lr=cfg.lr)

    scheduler = build_scheduler(cfg, optimizer, steps_per_epoch=5)

    assert scheduler.total_steps == 20


def test_onecycle_scheduler_requires_steps_per_epoch() -> None:
    cfg = TrainConfig(scheduler="onecycle", epochs=4, lr=0.01)
    optimizer = torch.optim.AdamW(nn.Linear(2, 1).parameters(), lr=cfg.lr)

    with pytest.raises(ValueError, match="steps_per_epoch"):
        build_scheduler(cfg, optimizer)
