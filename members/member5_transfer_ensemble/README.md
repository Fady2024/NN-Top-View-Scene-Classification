# Member 5 — Transfer Learning (Bonus) + Ensemble + Submission

1. Register your pretrained transfer-learning model in `src/scene_clf/models/__init__.py` and export its `.npy` probabilities via `pipelines/03_evaluate_and_export.py`.
2. Combine all members' `*_val_probs.npy` and `*_test_probs.npy` using `pipelines/04_ensemble_and_submit.py` to generate `members/member5_transfer_ensemble/submission.csv` and `ensemble_metrics.json`.
