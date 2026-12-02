# Member 3 — Vision Transformer (Model 3, Required, From Scratch)

1. Add your ViT class in `src/scene_clf/models/vit_scratch.py` (patch embedding, positional embedding, multi-head self-attention, MLP, LayerNorm — written from scratch).
2. Register it in `src/scene_clf/models/__init__.py` (`MODEL_REGISTRY["vit_scratch"] = ...`).
3. Add your config in `configs/vit_scratch.json` pointing to `"split_csv": "shared/split.csv"` and `"out_dir": "members/member3_vit/runs"`.
4. Train & export using `pipelines/02_train.py` and `pipelines/03_evaluate_and_export.py` into `members/member3_vit/outputs/`.
