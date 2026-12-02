"""Tests for the shared scene_clf pipeline: data, split.csv, models, metrics, and ensemble."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scene_clf.config import DataConfig, ModelConfig
from scene_clf.constants import CLASSES
from scene_clf.data import (
    load_split_csv,
    make_train_val_loaders,
    save_split_csv,
    stratified_split,
)
from scene_clf.models import build_model
from scene_clf.training.metrics import accuracy, confusion_matrix, per_class_accuracy


def _make_synthetic_data(root: Path, per_class: int = 5) -> None:
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "test").mkdir(parents=True, exist_ok=True)
    rows = []
    for cls in CLASSES:
        for i in range(per_class):
            img_id = f"{cls}_{i}"
            Image.new("RGB", (64, 64), color=(i * 40, 100, 150)).save(root / "data" / f"{img_id}.jpg")
            rows.append((img_id, cls))
    with open(root / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "label"])
        w.writerows(rows)

    with open(root / "test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id"])
        for i in range(3):
            img_id = f"test_{i}"
            Image.new("RGB", (64, 64), color=(10, 20, 30)).save(root / "test" / f"{img_id}.jpg")
            w.writerow([img_id])


def test_split_csv_roundtrip_and_loaders(tmp_path: Path) -> None:
    _make_synthetic_data(tmp_path, per_class=5)
    samples = [(f"{cls}_{i}", cls) for cls in CLASSES for i in range(5)]
    tr_idx, va_idx = stratified_split([c for _, c in samples], val_fraction=0.20, seed=42)
    split_path = tmp_path / "split.csv"
    save_split_csv(samples, tr_idx, va_idx, split_path)
    tr_s, va_s = load_split_csv(split_path)
    assert len(tr_s) == len(tr_idx)
    assert len(va_s) == len(va_idx)

    cfg = DataConfig(root=str(tmp_path), split_csv=str(split_path), image_size=64, batch_size=8, num_workers=0)
    tr_loader, va_loader = make_train_val_loaders(cfg)
    assert len(tr_loader.dataset) == len(tr_idx)
    assert len(va_loader.dataset) == len(va_idx)


def test_baseline_models_forward() -> None:
    x = torch.randn(2, 3, 224, 224)
    for name in ("simple_cnn", "vgg_style"):
        model = build_model(ModelConfig(name=name, num_classes=11))
        out = model(x)
        assert out.shape == (2, 11)
        assert model.num_parameters() > 0


def test_metrics() -> None:
    y_true = [0, 1, 2, 0]
    y_pred = [0, 2, 2, 0]
    assert accuracy(y_true, y_pred) == 0.75
    cm = confusion_matrix(y_true, y_pred, num_classes=3)
    assert cm.shape == (3, 3)
    assert cm[0, 0] == 2 and cm[1, 2] == 1
    pca = per_class_accuracy(y_true, y_pred, num_classes=3)
    assert pca[0] == 1.0 and pca[1] == 0.0
