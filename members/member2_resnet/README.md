# Member 2 — ResNet-style Network (Model 2, From Scratch)

1. Add your residual network class in `src/scene_clf/models/residual_cnn.py` (inheriting `ImageClassifier`, layers built from scratch).
2. Register it in `src/scene_clf/models/__init__.py` (`MODEL_REGISTRY["residual_cnn"] = ...`).
3. Add your config in `configs/residual_cnn.json` pointing to `"split_csv": "shared/split.csv"` and `"out_dir": "members/member2_resnet/runs"`.
4. Train & export using `pipelines/02_train.py` and `pipelines/03_evaluate_and_export.py` into `members/member2_resnet/outputs/`.
