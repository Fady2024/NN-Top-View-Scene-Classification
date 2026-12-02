"""Splitting, split.csv export/loading, and DataLoader construction."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import DataConfig
from .dataset import SceneDataset, TestDataset, read_id_csv, read_labels_csv
from .transforms import build_eval_transforms, build_heavy_train_transforms, build_train_transforms


def stratified_split(
    labels: Sequence[str], val_fraction: float, seed: int
) -> Tuple[List[int], List[int]]:
    """Class-stratified train/val index split."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for cls in sorted(set(labels)):
        cls_idx = np.flatnonzero(labels_arr == cls)
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_fraction)))
        val_idx.extend(cls_idx[:n_val].tolist())
        train_idx.extend(cls_idx[n_val:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def save_split_csv(
    samples: Sequence[Tuple[str, str]],
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    out_path: str | Path,
) -> None:
    """Save a shared split.csv (image_id,label,split) for the whole team."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "label", "split"])
        for i in train_idx:
            img_id, label = samples[i]
            writer.writerow([img_id, label, "train"])
        for i in val_idx:
            img_id, label = samples[i]
            writer.writerow([img_id, label, "val"])


def load_split_csv(path: str | Path) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Load train and val (image_id, label) lists from a shared split.csv."""
    train_samples: List[Tuple[str, str]] = []
    val_samples: List[Tuple[str, str]] = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pair = (row["image_id"], row["label"])
            if row["split"] == "train":
                train_samples.append(pair)
            elif row["split"] == "val":
                val_samples.append(pair)
            else:
                raise ValueError(f"Unknown split value: {row['split']!r}")
    return train_samples, val_samples


def stratified_kfold(
    labels: Sequence[str], n_folds: int, seed: int
) -> List[Tuple[List[int], List[int]]]:
    """Return n_folds (train_idx, val_idx) stratified splits."""
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels)
    fold_indices = np.zeros(len(labels), dtype=int)
    for cls in sorted(set(labels)):
        cls_idx = np.flatnonzero(labels_arr == cls)
        rng.shuffle(cls_idx)
        for i, idx in enumerate(cls_idx):
            fold_indices[idx] = i % n_folds

    folds = []
    for fold in range(n_folds):
        val_idx = np.flatnonzero(fold_indices == fold).tolist()
        train_idx = np.flatnonzero(fold_indices != fold).tolist()
        rng2 = np.random.default_rng(seed + fold)
        rng2.shuffle(train_idx)
        rng2.shuffle(val_idx)
        folds.append((train_idx, val_idx))
    return folds


def _choose_train_transforms(cfg: DataConfig):
    """Select the train transform pipeline based on config."""
    if getattr(cfg, "heavy_augment", False):
        return build_heavy_train_transforms(cfg.image_size)
    if cfg.augment:
        return build_train_transforms(cfg.image_size)
    return build_eval_transforms(cfg.image_size)


def make_train_val_loaders(cfg: DataConfig) -> Tuple[DataLoader, DataLoader]:
    """Build train and validation loaders (from split_csv if set, else stratified_split)."""
    root = Path(cfg.root)
    if cfg.split_csv:
        train_samples, val_samples = load_split_csv(cfg.split_csv)
    else:
        samples = read_labels_csv(root / cfg.labels_csv)
        labels = [label for _, label in samples]
        train_idx, val_idx = stratified_split(labels, cfg.val_fraction, cfg.seed)
        train_samples = [samples[i] for i in train_idx]
        val_samples = [samples[i] for i in val_idx]

    image_dir = root / cfg.train_dir
    train_tf = _choose_train_transforms(cfg)
    train_ds = SceneDataset(image_dir, train_samples, transform=train_tf)
    val_ds = SceneDataset(image_dir, val_samples, transform=build_eval_transforms(cfg.image_size))

    generator = np.random.Generator(np.random.PCG64(cfg.seed))
    torch_seed = int(generator.integers(0, 2**31 - 1))

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(torch_seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def make_full_train_loader(cfg: DataConfig) -> DataLoader:
    """Build a loader using ALL labeled data (no val split)."""
    root = Path(cfg.root)
    samples = read_labels_csv(root / cfg.labels_csv)
    image_dir = root / cfg.train_dir
    train_tf = _choose_train_transforms(cfg)
    train_ds = SceneDataset(image_dir, samples, transform=train_tf)

    generator = np.random.Generator(np.random.PCG64(cfg.seed))
    torch_seed = int(generator.integers(0, 2**31 - 1))

    return DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(torch_seed),
    )


def make_test_loader(cfg: DataConfig) -> DataLoader:
    """Build the test loader in test.csv order."""
    root = Path(cfg.root)
    image_ids = read_id_csv(root / cfg.test_csv)
    test_ds = TestDataset(
        root / cfg.test_dir, image_ids, transform=build_eval_transforms(cfg.image_size)
    )
    return DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
