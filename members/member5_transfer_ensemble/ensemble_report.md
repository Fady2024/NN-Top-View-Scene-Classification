# Member 5 — Ensemble Evaluation Report

- **Canonical validation split:** `shared/split.csv` (2,296 samples)
- **Test set predictions:** 1,100 rows written to `submission.csv`
- **Selected ensemble strategy:** `equal_soft_vote` (weights: `[0.3333, 0.3333, 0.3333]`)
- **Ensemble validation accuracy:** **0.9774** (5-fold OOF: **0.9774**, **+1.01%** over best single model `m2_residual_cnn_onecycle` at `0.9673`)

## Individual Canonical-Split Models

| Model | Member | Val Acc | NLL |
| :--- | :--- | :---: | :---: |
| `m2_residual_cnn_onecycle` | Member 2 (ResNet-style CNN, OneCycle) | `0.9673` | `0.1273` |
| `m3_vit_scratch` | Member 3 (ViT From Scratch) | `0.9229` | `0.3052` |
| `m4_mobilenet_se` | Member 4 (MobileNet + SE) | `0.9669` | `0.1991` |

## Ensemble Strategy Comparison (5-Fold Stratified CV)

| Strategy | 5-Fold OOF Acc | Full Val Acc | NLL | Weights |
| :--- | :---: | :---: | :---: | :--- |
| `equal_soft_vote` | `0.9774` | `0.9774` | `0.1546` | `[0.3333, 0.3333, 0.3333]` |
| `equal_geom_vote` | `0.9769` | `0.9769` | `0.0747` | `[0.3333, 0.3333, 0.3333]` |
| `cv_accuracy_weighted` | `0.9765` | `0.9778` | `0.1433` | `[0.38, 0.21, 0.41]` |
| `cv_temp_calibrated_nll` | `0.9739` | `0.9747` | `0.0871` | `[0.5715, 0.0, 0.4285]` |
| `cv_logistic_stacking` | `0.9734` | `0.9734` | `0.0824` | `None` |

## Per-Class Validation Accuracy (Selected Ensemble)

| Class | Accuracy |
| :--- | :---: |
| `baseball_field` | `0.9783` |
| `beach` | `0.9909` |
| `dense_residential` | `0.9685` |
| `farmland` | `0.9813` |
| `forest` | `0.9789` |
| `harbor` | `0.9907` |
| `medium_residential` | `0.9394` |
| `parking_lot` | `0.9908` |
| `river` | `0.9820` |
| `sparse_residential` | `0.9500` |
| `storage_tanks` | `0.9953` |

## Member 1 (`vgg_style`, `shared/split_85_15.csv`) Check

Member 1 exported `val_probs.npy` on `shared/split_85_15.csv` (1,720 samples, a strict subset of `shared/split.csv`).
- `vgg_style` on 1,720 val samples: `0.9297`
- Canonical ensemble on the same 1,720 val samples: `0.9779`
- Adding Member 1 sweep: `{'w_m1=0.05': 0.9773, 'w_m1=0.10': 0.9773, 'w_m1=0.15': 0.9773}`
