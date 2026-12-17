"""Member 5: Self-contained transfer-learning training & probability export script.

Registers Member 5's transfer-learning backbones in ``scene_clf.models.MODEL_REGISTRY``
at runtime (without modifying ``src/``), trains via ``scene_clf.training.Trainer``,
evaluates with optional 8-way dihedral TTA, and exports:
  - <prefix>_val_probs.npy
  - <prefix>_test_probs.npy
  - <prefix>_metrics.json
  - <prefix>_submission.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_MEMBER5_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _MEMBER5_DIR.parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_MEMBER5_DIR) not in sys.path:
    sys.path.insert(0, str(_MEMBER5_DIR))

from scene_clf.config import Config
from scene_clf.constants import CLASSES, IDX_TO_CLASS
from scene_clf.data import make_test_loader, make_train_val_loaders
from scene_clf.data.dataset import read_id_csv, read_labels_csv
from scene_clf.inference.predict import predict_logits, write_submission
from scene_clf.models import build_model
from scene_clf.seed import resolve_device, set_seed
from scene_clf.training import Trainer
from scene_clf.training.metrics import accuracy, confusion_matrix, per_class_accuracy
from transfer_model import register_transfer_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to transfer-learning JSON config")
    parser.add_argument("--data-root", help="Override config.data.root")
    parser.add_argument("--split-csv", help="Override config.data.split_csv")
    parser.add_argument("--run-dir", help="Override config.train.out_dir")
    parser.add_argument(
        "--export-dir",
        default=str(_MEMBER5_DIR / "outputs"),
        help="Directory for *_val_probs.npy, *_test_probs.npy, *_metrics.json",
    )
    parser.add_argument("--prefix", help="Output filename prefix (defaults to config stem)")
    parser.add_argument("--epochs", type=int, help="Override config.train.epochs")
    parser.add_argument("--resume", action="store_true", help="Resume from run_dir/state.pt")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and export from run_dir/best.pt",
    )
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="Disable 8-way dihedral TTA during export",
    )
    args = parser.parse_args()

    register_transfer_models()

    cfg = Config.from_json(args.config)
    if args.data_root:
        cfg.data.root = args.data_root
    if args.split_csv:
        cfg.data.split_csv = args.split_csv
    if args.run_dir:
        cfg.train.out_dir = args.run_dir
    if args.epochs is not None:
        cfg.train.epochs = args.epochs

    prefix = args.prefix or Path(args.config).stem
    run_dir = Path(cfg.train.out_dir)
    export_dir = Path(args.export_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    train_loader, val_loader = make_train_val_loaders(cfg.data)
    test_loader = make_test_loader(cfg.data)
    test_ids = read_id_csv(Path(cfg.data.root) / cfg.data.test_csv)

    model = build_model(cfg.model)
    params = model.num_parameters(trainable_only=False)
    print(
        f"model={cfg.model.name} "
        f"backbone={cfg.model.extra.get('backbone_name')} params={params:,}"
    )

    ckpt_path = run_dir / "best.pt"
    if not args.eval_only:
        cfg.to_json(run_dir / "config.json")
        train_labels = [
            label
            for _, label in read_labels_csv(Path(cfg.data.root) / cfg.data.labels_csv)
        ]
        label_to_idx = train_loader.dataset.class_to_idx
        train_label_idx = [label_to_idx[label] for label in train_labels]

        trainer = Trainer(
            model,
            train_loader,
            val_loader,
            cfg.train,
            train_labels=train_label_idx,
            num_classes=cfg.model.num_classes,
        )
        state_path = run_dir / "state.pt"
        if args.resume and state_path.exists():
            trainer.load_state()
            print(f"Resuming from epoch {trainer._start_epoch}", flush=True)

        trainer.fit()
        report = trainer.evaluate()
        print(f"Best checkpoint single-pass val_acc={report['val_acc']:.4f}")

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state"])
    model = model.to(device)

    use_tta_8way = not args.no_tta
    val_probs = predict_logits(model, val_loader, device, tta_8way=use_tta_8way).cpu().numpy()
    test_probs = predict_logits(model, test_loader, device, tta_8way=use_tta_8way).cpu().numpy()

    y_true = [y for _, y in val_loader.dataset.samples]
    label_to_idx = val_loader.dataset.class_to_idx
    y_true_idx = [label_to_idx[y] for y in y_true]
    y_pred_idx = val_probs.argmax(axis=1).tolist()

    val_acc = accuracy(y_true_idx, y_pred_idx)
    cm = confusion_matrix(y_true_idx, y_pred_idx, cfg.model.num_classes).tolist()
    per_cls = {
        CLASSES[k]: round(v, 4)
        for k, v in per_class_accuracy(y_true_idx, y_pred_idx, cfg.model.num_classes).items()
    }

    np.save(export_dir / f"{prefix}_val_probs.npy", val_probs)
    np.save(export_dir / f"{prefix}_test_probs.npy", test_probs)
    write_submission(
        export_dir / f"{prefix}_submission.csv",
        test_ids,
        [IDX_TO_CLASS[i] for i in test_probs.argmax(axis=1).tolist()],
    )

    metrics = {
        "model": prefix,
        "backbone": cfg.model.extra.get("backbone_name", cfg.model.name),
        "tta_8way": use_tta_8way,
        "params": params,
        "val_acc": round(val_acc, 4),
        "per_class_acc": per_cls,
        "confusion_matrix": cm,
        "classes": CLASSES,
    }
    (export_dir / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"Exported {prefix} (tta_8way={use_tta_8way}): "
        f"val_acc={val_acc:.4f}, val_probs={val_probs.shape}, test_probs={test_probs.shape}"
    )


if __name__ == "__main__":
    main()
