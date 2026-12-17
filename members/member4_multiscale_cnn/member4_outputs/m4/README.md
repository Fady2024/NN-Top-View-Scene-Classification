# Member 4 — Multi-scale / Efficient CNN (Model 4, From Scratch)

1. Add your Inception-style or MobileNet/SE-style CNN in `src/scene_clf/models/`.
2. Register it in `src/scene_clf/models/__init__.py`.
3. Add your config in `configs/` pointing to `"split_csv": "shared/split.csv"` and `"out_dir": "members/member4_multiscale_cnn/runs"`.
4. Train & export using `pipelines/02_train.py` and `pipelines/03_evaluate_and_export.py` into `members/member4_multiscale_cnn/outputs/`.
