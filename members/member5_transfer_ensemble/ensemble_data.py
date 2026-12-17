"""Data loading and model discovery for Member 5 ensemble runs."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_MEMBER5_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _MEMBER5_DIR.parent.parent


@dataclass
class MemberModel:
    name: str
    member: str
    val_probs: np.ndarray
    test_probs: np.ndarray
    val_path: str
    test_path: str


def load_classes(classes_json: Path) -> Tuple[List[str], Dict[str, int]]:
    data = json.loads(classes_json.read_text())
    classes = data["classes"]
    return classes, {c: i for i, c in enumerate(classes)}


def load_val_split(split_csv: Path) -> List[Tuple[str, str]]:
    with open(split_csv, newline="") as f:
        return [
            (row["image_id"], row["label"])
            for row in csv.DictReader(f)
            if row["split"] == "val"
        ]


def resolve_test_ids(test_csv: Path) -> List[str]:
    """Read test image IDs from Data/test.csv, or verify & reuse member submissions."""
    if test_csv.exists():
        with open(test_csv, newline="") as f:
            return [r["image_id"] for r in csv.DictReader(f)]

    candidate_subs = [
        _REPO_ROOT / "members/member1_baseline_cnn/outputs/vgg_style_submission.csv",
        _REPO_ROOT
        / "members/member2_resnet/member2_resnet_results/outputs/"
        "residual_cnn_adamw_onecycle/residual_cnn_submission.csv",
        _REPO_ROOT / "members/member3_vit/outputs/vit_scratch_submission.csv",
        _REPO_ROOT / "members/member4_multiscale_cnn/outputs/mobilenet_se_submission.csv",
    ]
    ref_ids: Optional[List[str]] = None
    for sub in candidate_subs:
        if sub.exists():
            with open(sub, newline="") as f:
                ids = [r["image_id"] for r in csv.DictReader(f)]
            if ref_ids is None:
                ref_ids = ids
            elif ids != ref_ids:
                raise ValueError(f"Test image_id order mismatch in {sub}")
    if ref_ids is None:
        raise FileNotFoundError(
            f"Neither {test_csv} nor any member *_submission.csv exists to obtain test image_ids."
        )
    return ref_ids


def discover_canonical_models(expected_n_val: int, expected_n_test: int) -> List[MemberModel]:
    """Discover canonical-split (shared/split.csv) probability exports across members."""
    candidates: List[Tuple[str, str, Path, Path]] = [
        (
            "m2_residual_cnn_onecycle",
            "Member 2 (ResNet-style CNN, OneCycle)",
            _REPO_ROOT
            / "members/member2_resnet/member2_resnet_results/outputs/"
            "residual_cnn_adamw_onecycle/residual_cnn_val_probs.npy",
            _REPO_ROOT
            / "members/member2_resnet/member2_resnet_results/outputs/"
            "residual_cnn_adamw_onecycle/residual_cnn_test_probs.npy",
        ),
        (
            "m3_vit_scratch",
            "Member 3 (ViT From Scratch)",
            _REPO_ROOT / "members/member3_vit/outputs/vit_scratch_val_probs.npy",
            _REPO_ROOT / "members/member3_vit/outputs/vit_scratch_test_probs.npy",
        ),
        (
            "m4_mobilenet_se",
            "Member 4 (MobileNet + SE)",
            _REPO_ROOT / "members/member4_multiscale_cnn/outputs/mobilenet_se_val_probs.npy",
            _REPO_ROOT / "members/member4_multiscale_cnn/outputs/mobilenet_se_test_probs.npy",
        ),
    ]

    # Also auto-discover any Member 5 transfer-learning exports in outputs/
    m5_out = _MEMBER5_DIR / "outputs"
    if m5_out.exists():
        for val_file in sorted(m5_out.glob("*_val_probs.npy")):
            prefix = val_file.name.replace("_val_probs.npy", "")
            test_file = m5_out / f"{prefix}_test_probs.npy"
            if test_file.exists():
                candidates.append((f"m5_{prefix}", f"Member 5 ({prefix})", val_file, test_file))

    models: List[MemberModel] = []
    for name, member, vp, tp in candidates:
        if not vp.exists() or not tp.exists():
            continue
        val_p = np.load(vp).astype(np.float64)
        test_p = np.load(tp).astype(np.float64)
        if val_p.shape[0] != expected_n_val or test_p.shape[0] != expected_n_test:
            raise ValueError(
                f"{name} shape mismatch: got val={val_p.shape}, test={test_p.shape}; "
                f"expected ({expected_n_val}, C) and ({expected_n_test}, C)"
            )
        models.append(
            MemberModel(
                name=name,
                member=member,
                val_probs=val_p,
                test_probs=test_p,
                val_path=str(vp.relative_to(_REPO_ROOT)).replace("\\", "/"),
                test_path=str(tp.relative_to(_REPO_ROOT)).replace("\\", "/"),
            )
        )
    if not models:
        raise RuntimeError("No canonical-split model probability files found.")
    return models
