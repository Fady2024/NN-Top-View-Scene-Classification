"""Test-set inference -> submission CSV.

Writes exactly the format the competition scores: a header
``image_id,label`` and one row per id in test.csv order, labels spelled
exactly as the class table. Supports:
  - No TTA (single forward pass)
  - Horizontal flip TTA
  - 8-way dihedral TTA (4 rotations * 2 flips)
  - Multi-model ensemble with soft voting
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Sequence

import torch
from torch.utils.data import DataLoader

from ..constants import IDX_TO_CLASS, NUM_CLASSES
from ..seed import resolve_device


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta_flip: bool = False,
    tta_8way: bool = False,
) -> torch.Tensor:
    """Return softmax probabilities (N, num_classes) for every loader item."""
    model.eval()
    all_probs = []
    for images, _ in loader:
        images = images.to(device)
        if tta_8way:
            # 8 dihedral orientations (4 rotations * 2 flips)
            preds = torch.zeros(images.shape[0], NUM_CLASSES, device=device)
            for k in range(4):
                rotated = torch.rot90(images, k, [2, 3])
                preds += model(rotated).softmax(dim=1)
                preds += model(torch.flip(rotated, dims=[3])).softmax(dim=1)
            all_probs.append(preds / 8.0)
        elif tta_flip:
            logits_orig = model(images).softmax(dim=1)
            logits_flip = model(torch.flip(images, dims=[3])).softmax(dim=1)
            all_probs.append((logits_orig + logits_flip) / 2.0)
        else:
            all_probs.append(model(images).softmax(dim=1))
    return torch.cat(all_probs, dim=0)


@torch.no_grad()
def predict_logits_multiscale(
    model: torch.nn.Module,
    loaders: List[DataLoader],
    device: torch.device,
) -> torch.Tensor:
    """Multi-scale 8-way TTA: predict at multiple resolutions and average.

    Each loader should supply images at a different resolution (e.g. 256, 288).
    All 8 dihedral orientations are used at each scale.
    """
    model.eval()
    scale_probs = []
    for loader in loaders:
        probs = predict_logits(model, loader, device, tta_8way=True)
        scale_probs.append(probs)
    return torch.stack(scale_probs).mean(dim=0)


@torch.no_grad()
def predict_labels(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta_flip: bool = False,
    tta_8way: bool = False,
) -> List[str]:
    """Predict one class name per loader item, in loader order."""
    probs = predict_logits(model, loader, device, tta_flip=tta_flip, tta_8way=tta_8way)
    return [IDX_TO_CLASS[i] for i in probs.argmax(dim=1).tolist()]


@torch.no_grad()
def ensemble_predict_labels(
    models: List[torch.nn.Module],
    loader: DataLoader,
    device: torch.device,
    tta_flip: bool = False,
    tta_8way: bool = False,
    weights: List[float] | None = None,
) -> List[str]:
    """Ensemble multiple models with weighted soft voting.

    ``weights`` defaults to equal weighting if not provided.
    """
    if weights is None:
        weights = [1.0 / len(models)] * len(models)
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    ensemble_probs = None
    for model, w in zip(models, weights):
        probs = predict_logits(model, loader, device, tta_flip=tta_flip, tta_8way=tta_8way)
        if ensemble_probs is None:
            ensemble_probs = w * probs
        else:
            ensemble_probs += w * probs

    return [IDX_TO_CLASS[i] for i in ensemble_probs.argmax(dim=1).tolist()]


def write_submission(path: str | Path, image_ids: Sequence[str], labels: Sequence[str]) -> None:
    if len(image_ids) != len(labels):
        raise ValueError("one label required per image_id")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "label"])
        writer.writerows(zip(image_ids, labels))


def predict_to_csv(
    model: torch.nn.Module,
    loader: DataLoader,
    image_ids: Sequence[str],
    out_path: str | Path,
    device: str = "auto",
    tta_flip: bool = False,
) -> None:
    resolved = resolve_device(device)
    labels = predict_labels(model.to(resolved), loader, resolved, tta_flip=tta_flip)
    write_submission(out_path, image_ids, labels)
