"""Member 5: Team Ensemble & Submission Pipeline.

Combines *_val_probs.npy and *_test_probs.npy from Members 2, 3, 4 (all on the
canonical 80/20 ``shared/split.csv``) plus any Member 5 transfer-learning
models in ``members/member5_transfer_ensemble/outputs/``, evaluates multiple
ensembling strategies using 5-fold stratified CV on validation predictions to
avoid overfitting ensemble weights, and writes:
  - members/member5_transfer_ensemble/submission.csv
  - members/member5_transfer_ensemble/ensemble_metrics.json
  - members/member5_transfer_ensemble/ensemble_report.md
  - members/member5_transfer_ensemble/outputs/ensemble_comparison.png
  - members/member5_transfer_ensemble/outputs/confusion_matrix.png

Also evaluates Member 1's ``vgg_style`` (exported on ``shared/split_85_15.csv``,
1,720 val samples which form a strict subset of ``shared/split.csv``) on the
1,720-sample intersection for completeness.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .ensemble_data import (
        _MEMBER5_DIR,
        _REPO_ROOT,
        discover_canonical_models,
        load_classes,
        load_val_split,
        resolve_test_ids,
    )
    from .ensemble_metrics import _nll, accuracy, confusion_matrix, per_class_accuracy
    from .ensemble_outputs import evaluate_member1_intersection, save_plots, write_submission
    from .ensemble_strategies import evaluate_strategies
else:
    from ensemble_data import (
        _MEMBER5_DIR,
        _REPO_ROOT,
        discover_canonical_models,
        load_classes,
        load_val_split,
        resolve_test_ids,
    )
    from ensemble_metrics import _nll, accuracy, confusion_matrix, per_class_accuracy
    from ensemble_outputs import evaluate_member1_intersection, save_plots, write_submission
    from ensemble_strategies import evaluate_strategies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-csv", default=str(_REPO_ROOT / "shared/split.csv"))
    parser.add_argument("--classes-json", default=str(_REPO_ROOT / "shared/classes.json"))
    parser.add_argument("--test-csv", default=str(_REPO_ROOT / "Data/test.csv"))
    parser.add_argument("--out-csv", default=str(_MEMBER5_DIR / "submission.csv"))
    parser.add_argument("--out-metrics", default=str(_MEMBER5_DIR / "ensemble_metrics.json"))
    parser.add_argument("--out-report", default=str(_MEMBER5_DIR / "ensemble_report.md"))
    args = parser.parse_args()

    classes, c2i = load_classes(Path(args.classes_json))
    val_samples = load_val_split(Path(args.split_csv))
    y_val = np.array([c2i[label] for _, label in val_samples], dtype=np.int64)
    test_ids = resolve_test_ids(Path(args.test_csv))

    models = discover_canonical_models(expected_n_val=len(y_val), expected_n_test=len(test_ids))
    strategies = evaluate_strategies(models, y_val)

    # Select best strategy by 5-fold OOF accuracy (tie-break by full_val_acc, then lower NLL)
    best_name = max(
        strategies,
        key=lambda k: (
            round(strategies[k]["oof_acc"], 6),
            round(strategies[k]["full_val_acc"], 6),
            -strategies[k]["nll"],
        ),
    )
    best = strategies[best_name]
    ens_val_probs = best["val_probs"]
    ens_test_probs = best["test_probs"]
    y_pred = ens_val_probs.argmax(axis=1)

    val_acc = accuracy(y_val, y_pred)
    cm = confusion_matrix(y_val, y_pred, len(classes))
    per_cls = per_class_accuracy(y_val, y_pred, classes)
    test_labels = [classes[i] for i in ens_test_probs.argmax(axis=1).tolist()]

    # Validate & write submission
    assert all(lbl in c2i for lbl in test_labels)
    assert len(test_labels) == len(test_ids)
    write_submission(Path(args.out_csv), test_ids, test_labels)

    # Pairwise error complementarity
    pairwise = {}
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            e1 = models[i].val_probs.argmax(1) != y_val
            e2 = models[j].val_probs.argmax(1) != y_val
            union = int((e1 | e2).sum())
            both = int((e1 & e2).sum())
            pairwise[f"{models[i].name} vs {models[j].name}"] = {
                "errors_a": int(e1.sum()),
                "errors_b": int(e2.sum()),
                "shared_errors": both,
                "error_jaccard": round(both / union, 4) if union else 0.0,
            }

    # Member 1 intersection check
    m1_check = (
        evaluate_member1_intersection(models, best["weights"], c2i)
        if best["weights"] is not None
        else None
    )

    individual_summary = [
        {
            "name": m.name,
            "member": m.member,
            "val_acc": round(accuracy(y_val, m.val_probs.argmax(1)), 4),
            "nll": round(_nll(m.val_probs, y_val), 4),
            "val_probs": m.val_path,
            "test_probs": m.test_path,
        }
        for m in models
    ]

    strategy_summary = {
        name: {
            "oof_acc": round(info["oof_acc"], 4),
            "full_val_acc": round(info["full_val_acc"], 4),
            "nll": round(info["nll"], 4),
            "weights": info["weights"],
        }
        for name, info in strategies.items()
    }

    metrics_payload = {
        "models": [m.name for m in models],
        "selected_strategy": best_name,
        "weights": best["weights"],
        "ensemble_val_acc": round(val_acc, 4),
        "ensemble_oof_acc": round(best["oof_acc"], 4),
        "num_val_samples": len(y_val),
        "num_test_samples": len(test_ids),
        "individual_models": individual_summary,
        "strategies": strategy_summary,
        "pairwise_error_diversity": pairwise,
        "member1_split_85_15_check": m1_check,
        "per_class_acc": per_cls,
        "confusion_matrix": cm.tolist(),
    }
    Path(args.out_metrics).write_text(json.dumps(metrics_payload, indent=2))

    # Save plots & markdown report
    save_plots(_MEMBER5_DIR / "outputs", models, y_val, strategies, best_name, cm, classes)

    best_single = max(individual_summary, key=lambda r: r["val_acc"])
    gain = val_acc - best_single["val_acc"]
    lines = [
        "# Member 5 — Ensemble Evaluation Report",
        "",
        f"- **Canonical validation split:** `shared/split.csv` ({len(y_val):,} samples)",
        f"- **Test set predictions:** {len(test_ids):,} rows written to `submission.csv`",
        f"- **Selected ensemble strategy:** `{best_name}` (weights: `{best['weights']}`)",
        f"- **Ensemble validation accuracy:** **{val_acc:.4f}** "
        f"(5-fold OOF: **{best['oof_acc']:.4f}**, "
        f"**+{gain * 100:.2f}%** over best single model "
        f"`{best_single['name']}` at `{best_single['val_acc']:.4f}`)",
        "",
        "## Individual Canonical-Split Models",
        "",
        "| Model | Member | Val Acc | NLL |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for item in individual_summary:
        lines.append(
            f"| `{item['name']}` | {item['member']} | "
            f"`{item['val_acc']:.4f}` | `{item['nll']:.4f}` |"
        )

    lines.extend([
        "",
        "## Ensemble Strategy Comparison (5-Fold Stratified CV)",
        "",
        "| Strategy | 5-Fold OOF Acc | Full Val Acc | NLL | Weights |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ])
    for sname, sinfo in strategy_summary.items():
        lines.append(
            f"| `{sname}` | `{sinfo['oof_acc']:.4f}` | "
            f"`{sinfo['full_val_acc']:.4f}` | `{sinfo['nll']:.4f}` | "
            f"`{sinfo['weights']}` |"
        )

    lines.extend([
        "",
        "## Per-Class Validation Accuracy (Selected Ensemble)",
        "",
        "| Class | Accuracy |",
        "| :--- | :---: |",
    ])
    for cls_name, cls_acc in per_cls.items():
        lines.append(f"| `{cls_name}` | `{cls_acc:.4f}` |")

    if m1_check is not None:
        lines.extend([
            "",
            "## Member 1 (`vgg_style`, `shared/split_85_15.csv`) Check",
            "",
            f"Member 1 exported `val_probs.npy` on `shared/split_85_15.csv` "
            f"({m1_check['n_val_intersection']:,} samples, a strict subset of "
            "`shared/split.csv`).",
            f"- `vgg_style` on 1,720 val samples: `{m1_check['m1_vgg_style_acc']:.4f}`",
            "- Canonical ensemble on the same 1,720 val samples: "
            f"`{m1_check['canonical_ensemble_on_1720_acc']:.4f}`",
            f"- Adding Member 1 sweep: `{m1_check['with_m1_weight_sweep']}`",
        ])

    Path(args.out_report).write_text("\n".join(lines) + "\n")
    print(
        f"Selected={best_name} | val_acc={val_acc:.4f} (OOF={best['oof_acc']:.4f}) | "
        f"Wrote {len(test_ids)} rows to {args.out_csv}"
    )


if __name__ == "__main__":
    main()
