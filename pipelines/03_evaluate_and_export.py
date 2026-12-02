"""Pipeline 03: Evaluate a trained checkpoint and export .npy probs + metrics.

Saves into --out-dir (per Team Plan Section 3.4):
  - <model>_val_probs.npy   (shape: N_val x 11)
  - <model>_test_probs.npy  (shape: N_test x 11)
  - <model>_metrics.json    (val_acc, params, per_class_acc, confusion_matrix)
  - <model>_submission.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scene_clf.config import Config
from scene_clf.constants import CLASSES, IDX_TO_CLASS
from scene_clf.data import make_test_loader, make_train_val_loaders
from scene_clf.data.dataset import read_id_csv
from scene_clf.inference.predict import predict_logits, write_submission
from scene_clf.models import build_model
from scene_clf.seed import resolve_device, set_seed
from scene_clf.training.metrics import accuracy, confusion_matrix, per_class_accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", help="Override config.data.root")
    parser.add_argument("--split-csv", help="Override config.data.split_csv (e.g. shared/split.csv)")
    parser.add_argument("--out-dir", required=True, help="Member output dir (e.g. members/member1_baseline_cnn/outputs)")
    parser.add_argument("--tta", action="store_true", help="Horizontal-flip TTA")
    parser.add_argument("--tta-8way", action="store_true", help="8-way dihedral TTA")
    args = parser.parse_args()

    cfg = Config.from_json(args.config)
    if args.data_root:
        cfg.data.root = args.data_root
    if args.split_csv:
        cfg.data.split_csv = args.split_csv

    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, val_loader = make_train_val_loaders(cfg.data)
    test_loader = make_test_loader(cfg.data)
    test_ids = read_id_csv(Path(cfg.data.root) / cfg.data.test_csv)

    model = build_model(cfg.model)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state"])
    model = model.to(device)

    val_probs = predict_logits(model, val_loader, device, tta_flip=args.tta, tta_8way=args.tta_8way).cpu().numpy()
    test_probs = predict_logits(model, test_loader, device, tta_flip=args.tta, tta_8way=args.tta_8way).cpu().numpy()

    y_true = [y for _, y in val_loader.dataset.samples]
    label_to_idx = val_loader.dataset.class_to_idx
    y_true_idx = [label_to_idx[y] for y in y_true]
    y_pred_idx = val_probs.argmax(axis=1).tolist()

    val_acc = accuracy(y_true_idx, y_pred_idx)
    cm = confusion_matrix(y_true_idx, y_pred_idx, cfg.model.num_classes).tolist()
    per_cls = {CLASSES[k]: round(v, 4) for k, v in per_class_accuracy(y_true_idx, y_pred_idx, cfg.model.num_classes).items()}
    params = model.num_parameters() if hasattr(model, "num_parameters") else sum(p.numel() for p in model.parameters())

    prefix = cfg.model.name
    np.save(out_dir / f"{prefix}_val_probs.npy", val_probs)
    np.save(out_dir / f"{prefix}_test_probs.npy", test_probs)
    write_submission(
        out_dir / f"{prefix}_submission.csv",
        test_ids,
        [IDX_TO_CLASS[i] for i in test_probs.argmax(axis=1).tolist()],
    )

    metrics = {
        "model": prefix,
        "params": params,
        "val_acc": round(val_acc, 4),
        "per_class_acc": per_cls,
        "confusion_matrix": cm,
        "classes": CLASSES,
    }
    (out_dir / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Exported {prefix}: val_acc={val_acc:.4f}, val_probs={val_probs.shape}, test_probs={test_probs.shape}")


if __name__ == "__main__":
    main()
