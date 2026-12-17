# Member 5 — Transfer Learning (Bonus) + Ensemble + Submission

Everything for Member 5 is self-contained inside `members/member5_transfer_ensemble/` (no edits to `src/`, `pipelines/`, or other members' folders).

## Contents

- `transfer_model.py` — `TransferClassifier` (inherits `scene_clf.models.base.ImageClassifier`) supporting `timm` pretrained backbones (`convnext_small.fb_in22k_ft_in1k`, `swin_small_patch4_window7_224.ms_in22k_ft_in1k`, `tf_efficientnetv2_s.in21k_ft_in1k`, `resnet50d`) with `torchvision` fallbacks and runtime registration into `MODEL_REGISTRY`.
- `configs/` — Transfer-learning JSON configs (`convnext_small.json`, `swin_small.json`, `resnet50_transfer.json`) aligned to `shared/split.csv` with `heavy_augment`, `freeze_backbone_epochs`, label smoothing, and Mixup/CutMix.
- `train_and_export_transfer.py` — Trains any transfer-learning config via `scene_clf.training.Trainer` and exports `*_val_probs.npy`, `*_test_probs.npy`, `*_metrics.json`, and `*_submission.csv` (with 8-way dihedral TTA by default) into `outputs/`.
- `kaggle_push/kaggle_member5.ipynb` (+ `kernel-metadata.json`) — Ready-to-run Kaggle GPU notebook that locates/downloads `Data/`, runs `train_and_export_transfer.py` for all 3 transfer backbones, runs `ensemble.py`, and packages `/kaggle/working/member5_results.zip`.
- `ensemble.py` — Combines all canonical-split (`shared/split.csv`, 2,296 val samples) probability exports from Members 2, 3, 4 (plus any Member 5 models in `outputs/`), compares 5 ensembling strategies using 5-fold stratified CV (`equal_soft_vote`, `equal_geom_vote`, `cv_accuracy_weighted`, `cv_temp_calibrated_nll`, `cv_logistic_stacking`), checks Member 1's `vgg_style` on the 1,720-sample `shared/split_85_15.csv` intersection, and writes:
  - `submission.csv` (1,100 test predictions)
  - `ensemble_metrics.json`
  - `ensemble_report.md`
  - `outputs/ensemble_comparison.png`, `outputs/confusion_matrix.png`

## Current Verified Ensemble Results (Members 2 + 3 + 4)

Evaluated on `shared/split.csv` (2,296 validation images):

| Model / Ensemble | Val Acc | Notes |
| :--- | :---: | :--- |
| `m2_residual_cnn_onecycle` | `0.9673` | Member 2 best ResNet-style CNN |
| `m3_vit_scratch` | `0.9229` | Member 3 ViT from scratch |
| `m4_mobilenet_se` | `0.9669` | Member 4 MobileNet + SE |
| **Team Ensemble (`equal_soft_vote`)** | **`0.9774`** | **+1.01% over best single model** |

## Usage

### Re-run Ensemble Locally (no GPU or `Data/` required)
```bash
python members/member5_transfer_ensemble/ensemble.py
```

### Train & Export Bonus Transfer Learning Models (on Kaggle / GPU with `Data/` and `torch`/`timm`)
```bash
python members/member5_transfer_ensemble/train_and_export_transfer.py \
  --config members/member5_transfer_ensemble/configs/convnext_small.json \
  --data-root Data \
  --split-csv shared/split.csv

python members/member5_transfer_ensemble/ensemble.py --test-csv Data/test.csv
```
