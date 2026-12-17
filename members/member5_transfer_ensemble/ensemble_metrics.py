"""Classification metrics used by Member 5 ensemble strategies."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[t, p] += 1
    return cm


def per_class_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str]
) -> Dict[str, float]:
    cm = confusion_matrix(y_true, y_pred, len(classes))
    out: Dict[str, float] = {}
    for idx, name in enumerate(classes):
        total = int(cm[idx].sum())
        out[name] = round(float(cm[idx, idx] / total), 4) if total > 0 else 0.0
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _nll(probs: np.ndarray, y: np.ndarray) -> float:
    clipped = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.log(clipped).mean())
