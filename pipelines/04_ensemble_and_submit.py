"""Pipeline 04: Member 5's ensemble & final submission pipeline.

Combines *_val_probs.npy and *_test_probs.npy from all team members,
evaluates the ensemble on shared/split.csv, and writes submission.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scene_clf.constants import CLASSES, CLASS_TO_IDX, IDX_TO_CLASS, NUM_CLASSES
from scene_clf.data import load_split_csv, read_id_csv
from scene_clf.inference.predict import write_submission
from scene_clf.training.metrics import accuracy, confusion_matrix, per_class_accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-probs", nargs="+", required=True, help="List of *_val_probs.npy paths")
    parser.add_argument("--test-probs", nargs="+", required=True, help="List of *_test_probs.npy paths (same order)")
    parser.add_argument("--weights", nargs="+", type=float, help="Optional weights per model (defaults to equal)")
    parser.add_argument("--split-csv", default="shared/split.csv", help="Canonical split.csv used by all members")
    parser.add_argument("--test-csv", default="Data/test.csv", help="Path to test.csv")
    parser.add_argument("--out-csv", default="members/member5_transfer_ensemble/submission.csv")
    parser.add_argument("--out-metrics", default="members/member5_transfer_ensemble/ensemble_metrics.json")
    args = parser.parse_args()

    if len(args.val_probs) != len(args.test_probs):
        parser.error("--val-probs and --test-probs must have the same number of files")

    weights: List[float]
    if args.weights:
        if len(args.weights) != len(args.val_probs):
            parser.error("--weights length must match --val-probs length")
        total = sum(args.weights)
        weights = [w / total for w in args.weights]
    else:
        weights = [1.0 / len(args.val_probs)] * len(args.val_probs)

    _, val_samples = load_split_csv(args.split_csv)
    y_true = [CLASS_TO_IDX[label] for _, label in val_samples]

    ens_val = sum(w * np.load(p) for w, p in zip(weights, args.val_probs))
    ens_test = sum(w * np.load(p) for w, p in zip(weights, args.test_probs))

    y_pred = ens_val.argmax(axis=1).tolist()
    val_acc = accuracy(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, NUM_CLASSES).tolist()
    per_cls = {CLASSES[k]: round(v, 4) for k, v in per_class_accuracy(y_true, y_pred, NUM_CLASSES).items()}

    test_ids = read_id_csv(args.test_csv)
    test_labels = [IDX_TO_CLASS[i] for i in ens_test.argmax(axis=1).tolist()]

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    write_submission(args.out_csv, test_ids, test_labels)

    summary = {
        "models": [Path(p).stem for p in args.val_probs],
        "weights": [round(w, 4) for w in weights],
        "ensemble_val_acc": round(val_acc, 4),
        "per_class_acc": per_cls,
        "confusion_matrix": cm,
    }
    Path(args.out_metrics).write_text(json.dumps(summary, indent=2))
    print(f"Ensemble val_acc={val_acc:.4f} | Wrote {len(test_ids)} predictions to {args.out_csv}")


if __name__ == "__main__":
    main()
