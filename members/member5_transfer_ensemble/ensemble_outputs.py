"""Submission, diagnostic, and plot output helpers for Member 5."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

if __package__:
    from .ensemble_data import MemberModel, load_val_split
    from .ensemble_metrics import accuracy, confusion_matrix
else:
    from ensemble_data import MemberModel, load_val_split
    from ensemble_metrics import accuracy, confusion_matrix

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def evaluate_member1_intersection(
    models: List[MemberModel],
    best_weights: Sequence[float],
    classes_map: Dict[str, int],
) -> Optional[dict]:
    """Check Member 1's vgg_style (exported on split_85_15.csv) on the 1,720 intersection."""
    m1_val_p = _REPO_ROOT / "members/member1_baseline_cnn/outputs/vgg_style_val_probs.npy"
    split_85_path = _REPO_ROOT / "shared/split_85_15.csv"
    split_80_path = _REPO_ROOT / "shared/split.csv"
    if not (m1_val_p.exists() and split_85_path.exists()):
        return None

    v80 = load_val_split(split_80_path)
    v85 = load_val_split(split_85_path)
    idx80_by_id = {img_id: i for i, (img_id, _) in enumerate(v80)}
    if not all(img_id in idx80_by_id for img_id, _ in v85):
        return None

    common_idx = np.array([idx80_by_id[img_id] for img_id, _ in v85])
    y85 = np.array([classes_map[label] for _, label in v85])
    p_m1 = np.load(m1_val_p).astype(np.float64)
    p_ens_1720 = sum(w * m.val_probs[common_idx] for w, m in zip(best_weights, models))

    acc_m1 = accuracy(y85, p_m1.argmax(1))
    acc_ens = accuracy(y85, p_ens_1720.argmax(1))
    sweep = {}
    for w1 in (0.05, 0.10, 0.15):
        p_mix = w1 * p_m1 + (1.0 - w1) * p_ens_1720
        sweep[f"w_m1={w1:.2f}"] = round(accuracy(y85, p_mix.argmax(1)), 4)

    return {
        "n_val_intersection": len(y85),
        "m1_vgg_style_acc": round(acc_m1, 4),
        "canonical_ensemble_on_1720_acc": round(acc_ens, 4),
        "with_m1_weight_sweep": sweep,
    }


def write_submission(out_csv: Path, image_ids: Sequence[str], labels: Sequence[str]) -> None:
    if len(image_ids) != len(labels):
        raise ValueError(f"Length mismatch: {len(image_ids)} ids vs {len(labels)} labels")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "label"])
        writer.writerows(zip(image_ids, labels))


def save_plots(
    out_dir: Path,
    models: List[MemberModel],
    y_val: np.ndarray,
    strategies: Dict[str, dict],
    best_strategy: str,
    cm: np.ndarray,
    classes: Sequence[str],
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Individual vs Ensemble accuracy comparison
    names = [m.name for m in models] + [f"ens:{best_strategy}"]
    accs = [accuracy(y_val, m.val_probs.argmax(1)) * 100 for m in models] + [
        strategies[best_strategy]["full_val_acc"] * 100
    ]
    colors = ["#4C78A8"] * len(models) + ["#E45756"]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(names, accs, color=colors)
    ax.set_ylim(min(accs) - 2.0, 100.0)
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title(
        "Individual Models vs Member 5 Team Ensemble "
        "(shared/split.csv, N=2,296)"
    )
    ax.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.15,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_dir / "ensemble_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Confusion matrix heatmap
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(
        f"Ensemble Confusion Matrix "
        f"({best_strategy}, acc={strategies[best_strategy]['full_val_acc']:.4f})"
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black",
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
