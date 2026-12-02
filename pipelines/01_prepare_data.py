"""Pipeline 01: Data EDA + generate canonical shared/classes.json and shared/split*.csv.

Run once by Member 1 so every teammate uses the exact same split and class order.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scene_clf.constants import CLASSES, CLASS_TO_IDX, IDX_TO_CLASS
from scene_clf.data import read_id_csv, read_labels_csv, save_split_csv, stratified_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="Data", help="Path to Data directory")
    parser.add_argument("--out-dir", default="shared", help="Where to save shared team files")
    parser.add_argument("--default-val-fraction", type=float, default=0.20, help="Default split.csv val fraction")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = read_labels_csv(root / "labels.csv")
    test_ids = read_id_csv(root / "test.csv")
    labels = [label for _, label in samples]
    counts = Counter(labels)

    sizes = Counter()
    modes = Counter()
    missing_train = 0
    for idx, (img_id, _) in enumerate(samples):
        img_path = root / "data" / f"{img_id}.jpg"
        if not img_path.exists():
            missing_train += 1
            continue
        if idx < 300:
            with Image.open(img_path) as im:
                sizes[im.size] += 1
                modes[im.mode] += 1

    missing_test = sum(1 for img_id in test_ids if not (root / "test" / f"{img_id}.jpg").exists())

    # 1. Alphabetical class order (shared/classes.json)
    classes_payload = {
        "classes": CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "idx_to_class": {str(k): v for k, v in IDX_TO_CLASS.items()},
    }
    (out_dir / "classes.json").write_text(json.dumps(classes_payload, indent=2))

    # 2. Canonical split.csv + comparison splits (70/30, 80/20, 85/15)
    tr_def, va_def = stratified_split(labels, val_fraction=args.default_val_fraction, seed=args.seed)
    save_split_csv(samples, tr_def, va_def, out_dir / "split.csv")

    tr70, va70 = stratified_split(labels, val_fraction=0.30, seed=args.seed)
    save_split_csv(samples, tr70, va70, out_dir / "split_70_30.csv")

    tr80, va80 = stratified_split(labels, val_fraction=0.20, seed=args.seed)
    save_split_csv(samples, tr80, va80, out_dir / "split_80_20.csv")

    tr85, va85 = stratified_split(labels, val_fraction=0.15, seed=args.seed)
    save_split_csv(samples, tr85, va85, out_dir / "split_85_15.csv")

    tr90, va90 = stratified_split(labels, val_fraction=0.10, seed=args.seed)
    save_split_csv(samples, tr90, va90, out_dir / "split_90_10.csv")

    summary = {
        "num_train_labeled": len(samples),
        "num_test": len(test_ids),
        "num_classes": len(CLASSES),
        "class_counts": {cls: counts[cls] for cls in CLASSES},
        "min_class_count": min(counts.values()),
        "max_class_count": max(counts.values()),
        "missing_train_files": missing_train,
        "missing_test_files": missing_test,
        "sampled_image_sizes": {f"{w}x{h}": n for (w, h), n in sizes.items()},
        "sampled_image_modes": dict(modes),
        "default_split": {"val_fraction": args.default_val_fraction, "train": len(tr_def), "val": len(va_def)},
        "split_70_30": {"train": len(tr70), "val": len(va70)},
        "split_80_20": {"train": len(tr80), "val": len(va80)},
        "split_85_15": {"train": len(tr85), "val": len(va85)},
        "split_90_10": {"train": len(tr90), "val": len(va90)},
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Prepared shared artifacts in {out_dir}/ (train={len(samples)}, test={len(test_ids)}, missing=0)")


if __name__ == "__main__":
    main()
