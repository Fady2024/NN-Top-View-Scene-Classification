"""Cross-validated probability blending strategies for Member 5."""

from __future__ import annotations

from itertools import product
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

if __package__:
    from .ensemble_data import MemberModel
    from .ensemble_metrics import _nll, _softmax, accuracy
else:
    from ensemble_data import MemberModel
    from ensemble_metrics import _nll, _softmax, accuracy


def _simplex_grid(n_models: int, step: float = 0.05) -> List[Tuple[float, ...]]:
    """Generate simplex weight tuples summing to 1.0."""
    steps = int(round(1.0 / step))
    if n_models <= 4:
        valid = []
        for combo in product(range(steps + 1), repeat=n_models):
            if sum(combo) == steps:
                valid.append(tuple(c / steps for c in combo))
        return valid
    # For >4 models, use Dirichlet random search + uniform
    rng = np.random.default_rng(42)
    valid = [tuple([1.0 / n_models] * n_models)]
    for _ in range(5000):
        w = rng.dirichlet(np.ones(n_models))
        valid.append(tuple(float(x) for x in w))
    return valid


def evaluate_strategies(
    models: List[MemberModel], y_val: np.ndarray, seed: int = 42
) -> Dict[str, dict]:
    """Compare ensemble strategies with 5-fold stratified CV on val predictions."""
    n_models = len(models)
    val_list = [m.val_probs for m in models]
    test_list = [m.test_probs for m in models]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results: Dict[str, dict] = {}

    # 1. Equal-weight soft voting
    w_eq = [1.0 / n_models] * n_models
    p_eq_val = sum(w * p for w, p in zip(w_eq, val_list))
    p_eq_test = sum(w * p for w, p in zip(w_eq, test_list))
    results["equal_soft_vote"] = {
        "oof_acc": accuracy(y_val, p_eq_val.argmax(1)),
        "full_val_acc": accuracy(y_val, p_eq_val.argmax(1)),
        "nll": _nll(p_eq_val, y_val),
        "weights": [round(w, 4) for w in w_eq],
        "val_probs": p_eq_val,
        "test_probs": p_eq_test,
    }

    # 2. Equal-weight geometric mean (log-probability average)
    eps = 1e-12
    log_val = sum(w * np.log(np.clip(p, eps, 1.0)) for w, p in zip(w_eq, val_list))
    log_test = sum(w * np.log(np.clip(p, eps, 1.0)) for w, p in zip(w_eq, test_list))
    p_geo_val = _softmax(log_val)
    p_geo_test = _softmax(log_test)
    results["equal_geom_vote"] = {
        "oof_acc": accuracy(y_val, p_geo_val.argmax(1)),
        "full_val_acc": accuracy(y_val, p_geo_val.argmax(1)),
        "nll": _nll(p_geo_val, y_val),
        "weights": [round(w, 4) for w in w_eq],
        "val_probs": p_geo_val,
        "test_probs": p_geo_test,
    }

    # 3. 5-fold CV accuracy-weighted soft voting (simplex search)
    grid = _simplex_grid(n_models, step=0.05)
    oof_preds = np.zeros_like(y_val)
    fold_weights = []
    for tr, va in skf.split(np.zeros(len(y_val)), y_val):
        best_acc = -1.0
        best_w = tuple(w_eq)
        for w in grid:
            blend = sum(wi * p[tr] for wi, p in zip(w, val_list))
            acc = float((blend.argmax(1) == y_val[tr]).mean())
            if acc > best_acc:
                best_acc = acc
                best_w = w
        fold_weights.append(best_w)
        oof_blend = sum(wi * p[va] for wi, p in zip(best_w, val_list))
        oof_preds[va] = oof_blend.argmax(1)

    mean_w = np.mean(fold_weights, axis=0)
    mean_w = (mean_w / mean_w.sum()).tolist()
    p_cv_val = sum(w * p for w, p in zip(mean_w, val_list))
    p_cv_test = sum(w * p for w, p in zip(mean_w, test_list))
    results["cv_accuracy_weighted"] = {
        "oof_acc": accuracy(y_val, oof_preds),
        "full_val_acc": accuracy(y_val, p_cv_val.argmax(1)),
        "nll": _nll(p_cv_val, y_val),
        "weights": [round(w, 4) for w in mean_w],
        "val_probs": p_cv_val,
        "test_probs": p_cv_test,
    }

    # 4. 5-fold CV temperature-calibrated NLL optimization
    log_vals = [np.log(np.clip(p, eps, 1.0)) for p in val_list]
    log_tests = [np.log(np.clip(p, eps, 1.0)) for p in test_list]
    oof_cal_probs = np.zeros_like(val_list[0])
    fold_temps = []
    fold_nll_weights = []
    for tr, va in skf.split(np.zeros(len(y_val)), y_val):
        temps = []
        cal_tr = []
        cal_va = []
        for lv in log_vals:
            res_t = minimize(
                lambda temperature: _nll(
                    _softmax(lv[tr] / temperature[0]),
                    y_val[tr],
                ),
                [1.0],
                bounds=[(0.05, 10.0)],
            )
            t_opt = float(res_t.x[0])
            temps.append(t_opt)
            cal_tr.append(_softmax(lv[tr] / t_opt))
            cal_va.append(_softmax(lv[va] / t_opt))

        def weighted_nll(weights: np.ndarray) -> float:
            positive_weights = [max(weight, 0.0) for weight in weights]
            weight_sum = sum(positive_weights) + eps
            blended_probs = sum(
                (weight / weight_sum) * model_probs
                for weight, model_probs in zip(positive_weights, cal_tr)
            )
            return _nll(blended_probs, y_val[tr])

        res_w = minimize(
            weighted_nll,
            w_eq,
            bounds=[(0.0, 1.0)] * n_models,
        )
        w_opt = np.maximum(res_w.x, 0.0)
        w_opt = (w_opt / (w_opt.sum() + eps)).tolist()
        fold_temps.append(temps)
        fold_nll_weights.append(w_opt)
        oof_cal_probs[va] = sum(wi * m for wi, m in zip(w_opt, cal_va))

    mean_temps = np.mean(fold_temps, axis=0).tolist()
    mean_nll_w = np.mean(fold_nll_weights, axis=0)
    mean_nll_w = (mean_nll_w / mean_nll_w.sum()).tolist()
    p_cal_val = sum(w * _softmax(lv / t) for w, lv, t in zip(mean_nll_w, log_vals, mean_temps))
    p_cal_test = sum(w * _softmax(lt / t) for w, lt, t in zip(mean_nll_w, log_tests, mean_temps))
    results["cv_temp_calibrated_nll"] = {
        "oof_acc": accuracy(y_val, oof_cal_probs.argmax(1)),
        "full_val_acc": accuracy(y_val, p_cal_val.argmax(1)),
        "nll": _nll(p_cal_val, y_val),
        "weights": [round(w, 4) for w in mean_nll_w],
        "temperatures": [round(t, 4) for t in mean_temps],
        "val_probs": p_cal_val,
        "test_probs": p_cal_test,
    }

    # 5. 5-fold CV logistic regression stacking on log-probs
    X_all = np.hstack(log_vals)
    X_test_all = np.hstack(log_tests)
    oof_stack = np.zeros_like(val_list[0])
    test_stack = np.zeros_like(test_list[0])
    for tr, va in skf.split(X_all, y_val):
        clf = LogisticRegression(C=0.1, max_iter=1000)
        clf.fit(X_all[tr], y_val[tr])
        oof_stack[va] = clf.predict_proba(X_all[va])
        test_stack += clf.predict_proba(X_test_all) / 5.0
    results["cv_logistic_stacking"] = {
        "oof_acc": accuracy(y_val, oof_stack.argmax(1)),
        "full_val_acc": accuracy(y_val, oof_stack.argmax(1)),
        "nll": _nll(oof_stack, y_val),
        "weights": None,
        "val_probs": oof_stack,
        "test_probs": test_stack,
    }

    return results
