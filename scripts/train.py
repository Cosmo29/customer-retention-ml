"""Dual-mode production training pipeline for Cell2Cell churn prediction (USD economics).

Includes:
- Richer behavioral features + leak-free in-fold ServiceArea TargetEncoder
- Optuna tuning for XGBoost (20 trials, 5-fold StratifiedKFold on 80% train)
- 4-model 5-fold CV comparison: XGBoost vs LightGBM vs CatBoost vs BlendedGBDT (XGB+LGB+Cat)
- 3-way calibration comparison (uncalibrated vs sigmoid vs isotonic)
- Single frozen evaluation on 20% holdout test + Top-K & Persuadables USD ROI + SHAP + Drift profile

Run: .venv\\Scripts\\python.exe scripts/train.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib
import numpy as np
import optuna
import pandas as pd
from scipy.special import logit
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier  # noqa: F401 - preloads OpenMP runtime DLLs on Windows
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import (
    CALIBRATION_CV_SPLITS,
    CONTACT_COST_USD,
    CURRENCY_CODE,
    DATA_PATH,
    DEFAULT_TOPK_FRACTIONS,
    DRIFT_N_BINS,
    N_OPTUNA_TRIALS,
    N_OPTUNA_TRIALS_CAT,
    N_OPTUNA_TRIALS_LGB,
    N_OPTUNA_TRIALS_XGB,
    OPTUNA_CV_SPLITS,
    PERSUADABLE_LOWER_PROB,
    PERSUADABLE_UPPER_PROB,
    PROACTIVE_OFFER_SUCCESS_RATE,
    RANDOM_STATE,
    REACTIVE_CONTACT_COST_USD,
    REACTIVE_OFFER_SUCCESS_RATE,
    RECOMMENDED_TOPK,
    SERVICE_AREA_TOP_N,
    TARGET_ENCODER_CV_SPLITS,
    TEST_SIZE,
)
from backend.core.data_loader import clean_data, engineer_features, load_data
from backend.models.classifier import (
    BlendedGBDTClassifier,
    build_preprocessor,
    build_reference_profile,
    compute_shap_summary,
    prepare_feature_matrix,
)
from backend.utils.business_metrics import (
    calculate_business_impact,
    evaluate_persuadables_targeting,
    evaluate_topk_targeting,
    optimize_threshold,
)

ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "docs" / "figures"

DEFAULT_LGB_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
}

DEFAULT_CAT_PARAMS = {
    "iterations": 450,
    "learning_rate": 0.05,
    "depth": 6,
    "l2_leaf_reg": 5.0,
}


def _make_xgb_estimator(
    params: dict[str, Any],
    scale_pos_weight: float,
    random_state: int = RANDOM_STATE,
) -> XGBClassifier:
    """Instantiate an XGBClassifier with reproducible settings."""
    return XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )


def _make_lgb_estimator(
    params: dict[str, Any],
    scale_pos_weight: float,
    random_state: int = RANDOM_STATE,
) -> LGBMClassifier:
    """Instantiate a regularized LGBMClassifier."""
    return LGBMClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )


def _make_cat_estimator(
    params: dict[str, Any],
    scale_pos_weight: float,
    random_state: int = RANDOM_STATE,
) -> CatBoostClassifier:
    """Instantiate a regularized CatBoostClassifier."""
    return CatBoostClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        random_seed=random_state,
        thread_count=-1,
        verbose=0,
    )


def _precision_auc_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Combined Precision-oriented CV score balancing ranking (ROC-AUC) and positive precision (PR-AUC)."""
    return 0.5 * float(roc_auc_score(y_true, probs)) + 0.5 * float(average_precision_score(y_true, probs))


def _prepare_optuna_fold_cache(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_splits: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    """Precompute leak-free fold-preprocessed matrices once per Optuna study."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for tr_idx, val_idx in skf.split(X_train, y_train):
        X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train[val_idx]
        prep = build_preprocessor(
            X_tr,
            service_area_top_n=SERVICE_AREA_TOP_N,
            scale_numeric=False,
            target_encoder_cv=min(TARGET_ENCODER_CV_SPLITS, n_splits),
            random_state=random_state,
        )
        X_tr_proc = prep.fit_transform(X_tr, y_tr)
        X_val_proc = prep.transform(X_val)
        spw = float((y_tr == 0).sum()) / float(max((y_tr == 1).sum(), 1))
        fold_cache.append((X_tr_proc, y_tr, X_val_proc, y_val, spw))
    return fold_cache


def _run_optuna_study(
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    suggest_params_fn: Callable[[optuna.Trial], dict[str, Any]],
    build_estimator_fn: Callable[[dict[str, Any], float], Any],
    n_trials: int,
    random_state: int,
) -> tuple[dict[str, Any], float]:
    """Run an Optuna study maximizing 0.5 * ROC-AUC + 0.5 * PR-AUC with median pruning."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params_fn(trial)
        fold_scores: list[float] = []
        for step_idx, (X_tr_proc, y_tr, X_val_proc, y_val, spw) in enumerate(fold_cache):
            est = build_estimator_fn(params, spw)
            est.fit(X_tr_proc, y_tr)
            preds = est.predict_proba(X_val_proc)[:, 1]
            fold_scores.append(_precision_auc_score(y_val, preds))
            trial.report(float(np.mean(fold_scores)), step=step_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    sampler = optuna.samplers.TPESampler(seed=random_state)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params), float(study.best_value)


def tune_xgboost_optuna(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_trials: int = N_OPTUNA_TRIALS_XGB,
    n_splits: int = OPTUNA_CV_SPLITS,
    random_state: int = RANDOM_STATE,
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] | None = None,
) -> tuple[dict[str, Any], float]:
    """Tune XGBoost hyperparameters with Optuna optimizing 0.5*ROC-AUC + 0.5*PR-AUC inside X_train."""
    cache = fold_cache or _prepare_optuna_fold_cache(X_train, y_train, n_splits, random_state)

    def suggest_xgb(trial: optuna.Trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.14, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }

    return _run_optuna_study(
        fold_cache=cache,
        suggest_params_fn=suggest_xgb,
        build_estimator_fn=lambda p, spw: _make_xgb_estimator(p, scale_pos_weight=spw, random_state=random_state),
        n_trials=n_trials,
        random_state=random_state,
    )


def tune_lightgbm_optuna(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_trials: int = N_OPTUNA_TRIALS_LGB,
    n_splits: int = OPTUNA_CV_SPLITS,
    random_state: int = RANDOM_STATE,
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] | None = None,
) -> tuple[dict[str, Any], float]:
    """Tune LightGBM hyperparameters with Optuna optimizing 0.5*ROC-AUC + 0.5*PR-AUC inside X_train."""
    cache = fold_cache or _prepare_optuna_fold_cache(X_train, y_train, n_splits, random_state)
    min_child_low = 5 if len(X_train) < 1000 else 20
    min_child_high = 30 if len(X_train) < 1000 else 100

    def suggest_lgb(trial: optuna.Trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 550, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", min_child_low, min_child_high),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }

    return _run_optuna_study(
        fold_cache=cache,
        suggest_params_fn=suggest_lgb,
        build_estimator_fn=lambda p, spw: _make_lgb_estimator(p, scale_pos_weight=spw, random_state=random_state),
        n_trials=n_trials,
        random_state=random_state,
    )


def tune_catboost_optuna(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_trials: int = N_OPTUNA_TRIALS_CAT,
    n_splits: int = OPTUNA_CV_SPLITS,
    random_state: int = RANDOM_STATE,
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] | None = None,
) -> tuple[dict[str, Any], float]:
    """Tune CatBoost hyperparameters with Optuna optimizing 0.5*ROC-AUC + 0.5*PR-AUC inside X_train."""
    cache = fold_cache or _prepare_optuna_fold_cache(X_train, y_train, n_splits, random_state)
    iter_low = 100 if len(X_train) < 1000 else 200

    def suggest_cat(trial: optuna.Trial) -> dict[str, Any]:
        return {
            "iterations": trial.suggest_int("iterations", iter_low, 450, step=50),
            "depth": trial.suggest_int("depth", 4, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 12.0, log=True),
            "rsm": trial.suggest_float("rsm", 0.65, 1.0),
        }

    return _run_optuna_study(
        fold_cache=cache,
        suggest_params_fn=suggest_cat,
        build_estimator_fn=lambda p, spw: _make_cat_estimator(p, scale_pos_weight=spw, random_state=random_state),
        n_trials=n_trials,
        random_state=random_state,
    )


def learn_blend_weights(
    oof_xgb: np.ndarray,
    oof_lgb: np.ndarray,
    oof_cat: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float, float]:
    """Learn non-negative simplex weights (sum=1.0) maximizing 0.5*ROC-AUC + 0.5*PR-AUC on OOF scores."""
    p_xgb = np.asarray(oof_xgb, dtype=float)
    p_lgb = np.asarray(oof_lgb, dtype=float)
    p_cat = np.asarray(oof_cat, dtype=float)
    y_arr = np.asarray(y_true, dtype=int)

    best_weights = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    best_score = -1.0

    # Coarse 0.05 simplex grid (231 points)
    steps = np.linspace(0.0, 1.0, 21)
    for i, w0 in enumerate(steps):
        for w1 in steps[: 21 - i]:
            w2 = max(0.0, 1.0 - float(w0) - float(w1))
            blended = float(w0) * p_xgb + float(w1) * p_lgb + float(w2) * p_cat
            score = _precision_auc_score(y_arr, blended)
            if score > best_score:
                best_score = score
                best_weights = (float(w0), float(w1), float(w2))

    # Fine 0.01 local refinement around top coarse grid point
    c0, c1, _ = best_weights
    for dw0 in np.arange(-0.05, 0.051, 0.01):
        for dw1 in np.arange(-0.05, 0.051, 0.01):
            w0 = float(c0 + dw0)
            w1 = float(c1 + dw1)
            w2 = 1.0 - w0 - w1
            if w0 < -1e-9 or w1 < -1e-9 or w2 < -1e-9:
                continue
            w0 = max(0.0, w0)
            w1 = max(0.0, w1)
            w2 = max(0.0, w2)
            total = w0 + w1 + w2
            if total <= 0:
                continue
            w0, w1, w2 = w0 / total, w1 / total, w2 / total
            blended = w0 * p_xgb + w1 * p_lgb + w2 * p_cat
            score = _precision_auc_score(y_arr, blended)
            if score > best_score:
                best_score = score
                best_weights = (round(w0, 4), round(w1, 4), round(w2, 4))

    total = sum(best_weights)
    return (
        float(best_weights[0] / total),
        float(best_weights[1] / total),
        float(best_weights[2] / total),
    )


def compare_gbdt_candidates_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    best_xgb_params: dict[str, Any],
    lgb_params: dict[str, Any],
    cat_params: dict[str, Any],
    n_splits: int = CALIBRATION_CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, str, np.ndarray, tuple[float, float, float]]:
    """Compare tuned XGBoost, LightGBM, CatBoost, and learned-weight BlendedGBDT in 5-fold CV."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(skf.split(X_train, y_train))

    base_candidates = ["XGBoost", "LightGBM", "CatBoost"]
    oof_probs: dict[str, np.ndarray] = {m: np.zeros(len(X_train), dtype=float) for m in base_candidates}
    fit_times: dict[str, float] = {m: 0.0 for m in base_candidates}

    for tr_idx, val_idx in splits:
        X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
        X_val = X_train.iloc[val_idx]

        prep = build_preprocessor(
            X_tr,
            service_area_top_n=SERVICE_AREA_TOP_N,
            scale_numeric=False,
            target_encoder_cv=min(TARGET_ENCODER_CV_SPLITS, n_splits),
            random_state=random_state,
        )
        X_tr_proc = prep.fit_transform(X_tr, y_tr)
        X_val_proc = prep.transform(X_val)
        spw = float((y_tr == 0).sum()) / float(max((y_tr == 1).sum(), 1))

        t0 = time.perf_counter()
        xgb_clf = _make_xgb_estimator(best_xgb_params, scale_pos_weight=spw, random_state=random_state).fit(X_tr_proc, y_tr)
        fit_times["XGBoost"] += time.perf_counter() - t0
        oof_probs["XGBoost"][val_idx] = xgb_clf.predict_proba(X_val_proc)[:, 1]

        t1 = time.perf_counter()
        lgb_clf = _make_lgb_estimator(lgb_params, scale_pos_weight=spw, random_state=random_state).fit(X_tr_proc, y_tr)
        fit_times["LightGBM"] += time.perf_counter() - t1
        oof_probs["LightGBM"][val_idx] = lgb_clf.predict_proba(X_val_proc)[:, 1]

        t2 = time.perf_counter()
        cat_clf = _make_cat_estimator(cat_params, scale_pos_weight=spw, random_state=random_state).fit(X_tr_proc, y_tr)
        fit_times["CatBoost"] += time.perf_counter() - t2
        oof_probs["CatBoost"][val_idx] = cat_clf.predict_proba(X_val_proc)[:, 1]

    learned_weights = learn_blend_weights(
        oof_xgb=oof_probs["XGBoost"],
        oof_lgb=oof_probs["LightGBM"],
        oof_cat=oof_probs["CatBoost"],
        y_true=y_train,
    )
    oof_probs["BlendedGBDT"] = (
        learned_weights[0] * oof_probs["XGBoost"]
        + learned_weights[1] * oof_probs["LightGBM"]
        + learned_weights[2] * oof_probs["CatBoost"]
    )
    fit_times["BlendedGBDT"] = fit_times["XGBoost"] + fit_times["LightGBM"] + fit_times["CatBoost"]

    rows = []
    for name in [*base_candidates, "BlendedGBDT"]:
        probs = oof_probs[name]
        roc = float(roc_auc_score(y_train, probs))
        pr = float(average_precision_score(y_train, probs))
        rows.append(
            {
                "model": name,
                "roc_auc": roc,
                "pr_auc": pr,
                "combined_score": 0.5 * roc + 0.5 * pr,
                "brier_score": float(brier_score_loss(y_train, probs)),
                "fit_time_s": float(fit_times[name]),
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values(["combined_score", "roc_auc"], ascending=False).reset_index(drop=True)
    best_single = comparison_df[comparison_df["model"] != "BlendedGBDT"].iloc[0]
    blend_row = comparison_df[comparison_df["model"] == "BlendedGBDT"].iloc[0]

    # Only use BlendedGBDT if it strictly beats every individual tuned model on CV combined_score
    if float(blend_row["combined_score"]) > float(best_single["combined_score"]) + 1e-6:
        winner = "BlendedGBDT"
    else:
        winner = str(best_single["model"])

    return comparison_df, winner, oof_probs[winner], learned_weights


def _build_estimator_factory(
    model_name: str,
    best_xgb_params: dict[str, Any],
    lgb_params: dict[str, Any],
    cat_params: dict[str, Any],
    random_state: int,
    blend_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Callable[[float], Any]:
    """Return a factory (scale_pos_weight -> estimator) for the selected model family."""
    if model_name == "BlendedGBDT":
        return lambda spw: BlendedGBDTClassifier(
            xgb_params=best_xgb_params,
            lgb_params=lgb_params,
            cat_params=cat_params,
            weights=blend_weights,
            scale_pos_weight=spw,
            random_state=random_state,
        )
    if model_name == "LightGBM":
        return lambda spw: _make_lgb_estimator(lgb_params, scale_pos_weight=spw, random_state=random_state)
    if model_name == "CatBoost":
        return lambda spw: _make_cat_estimator(cat_params, scale_pos_weight=spw, random_state=random_state)
    return lambda spw: _make_xgb_estimator(best_xgb_params, scale_pos_weight=spw, random_state=random_state)


def compare_calibrations_cv(
    oof_raw_probs: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = CALIBRATION_CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compare uncalibrated, sigmoid, and isotonic calibration strictly out-of-fold on CV scores."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(skf.split(oof_raw_probs.reshape(-1, 1), y_train))

    raw_clipped = np.clip(np.asarray(oof_raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    raw_logits = logit(raw_clipped).reshape(-1, 1)

    oof_probs: dict[str, np.ndarray] = {
        "uncalibrated": raw_clipped.copy(),
        "sigmoid": np.zeros(len(y_train), dtype=float),
        "isotonic": np.zeros(len(y_train), dtype=float),
    }
    fit_times: dict[str, float] = {"uncalibrated": 0.0, "sigmoid": 0.0, "isotonic": 0.0}

    for tr_idx, val_idx in splits:
        y_tr = y_train[tr_idx]

        t0 = time.perf_counter()
        platt = LogisticRegression(C=1e6, solver="lbfgs")
        platt.fit(raw_logits[tr_idx], y_tr)
        fit_times["sigmoid"] += time.perf_counter() - t0
        oof_probs["sigmoid"][val_idx] = platt.predict_proba(raw_logits[val_idx])[:, 1]

        t1 = time.perf_counter()
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw_clipped[tr_idx], y_tr)
        fit_times["isotonic"] += time.perf_counter() - t1
        oof_probs["isotonic"][val_idx] = iso.predict(raw_clipped[val_idx])

    rows = []
    for method in ("uncalibrated", "sigmoid", "isotonic"):
        probs = oof_probs[method]
        rows.append(
            {
                "calibration_method": method,
                "roc_auc": float(roc_auc_score(y_train, probs)),
                "pr_auc": float(average_precision_score(y_train, probs)),
                "brier_score": float(brier_score_loss(y_train, probs)),
                "mean_pred_prob": float(np.mean(probs)),
                "fit_time_s": float(fit_times[method]),
            }
        )

    return pd.DataFrame(rows), oof_probs


def select_calibration_method(comparison_df: pd.DataFrame) -> str:
    """Select calibration method with lowest Brier score that preserves ranking ROC-AUC & PR-AUC."""
    by_method = comparison_df.set_index("calibration_method")
    min_brier = float(by_method["brier_score"].min())

    calibrated = by_method.loc[[m for m in ("sigmoid", "isotonic") if m in by_method.index]]
    if not calibrated.empty:
        near_min = calibrated[calibrated["brier_score"] <= min_brier + 0.002]
        if "sigmoid" in near_min.index and "isotonic" in near_min.index:
            sig_score = 0.5 * float(near_min.loc["sigmoid", "roc_auc"]) + 0.5 * float(near_min.loc["sigmoid", "pr_auc"])
            iso_score = 0.5 * float(near_min.loc["isotonic", "roc_auc"]) + 0.5 * float(near_min.loc["isotonic", "pr_auc"])
            if sig_score >= iso_score:
                return "sigmoid"
        return str(calibrated["brier_score"].idxmin())

    return str(by_method["brier_score"].idxmin())


def _compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    ltv_usd: np.ndarray,
    segments: pd.Series | None,
    contact_cost_usd: float,
    success_rate: float,
) -> dict[str, Any]:
    """Compute statistical and USD business metrics at threshold 0.50 and chosen threshold."""
    preds_050 = (probs >= 0.50).astype(int)
    preds_opt = (probs >= threshold).astype(int)
    impact_opt = calculate_business_impact(
        y_true=y_true,
        y_pred=preds_opt,
        ltv_usd=ltv_usd,
        segments=segments,
        contact_cost=contact_cost_usd,
        success_rate=success_rate,
    )
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier_score": float(brier_score_loss(y_true, probs)),
        "recall_050": float(recall_score(y_true, preds_050, zero_division=0)),
        "precision_050": float(precision_score(y_true, preds_050, zero_division=0)),
        "f1_050": float(f1_score(y_true, preds_050, zero_division=0)),
        "threshold_used": float(threshold),
        "recall_at_threshold": float(recall_score(y_true, preds_opt, zero_division=0)),
        "precision_at_threshold": float(precision_score(y_true, preds_opt, zero_division=0)),
        "f1_at_threshold": float(f1_score(y_true, preds_opt, zero_division=0)),
        "expected_net_profit_usd": float(impact_opt["expected_net_profit_usd"]),
        "roi_at_threshold": float(impact_opt["roi"]),
        "total_investment_usd": float(impact_opt["total_investment_usd"]),
        "gross_saved_usd": float(impact_opt["gross_saved_value_usd"]),
    }


def _plot_feature_importance(shap_df: pd.DataFrame, model_label: str, output_path: Path) -> None:
    """Save horizontal bar chart of Top-N global SHAP feature importances."""
    plot_df = shap_df.sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#ef4444" if val > 0 else "#2563eb" for val in plot_df["mean_shap"]]
    ax.barh(plot_df["feature"], plot_df["mean_abs_shap"], color=colors, alpha=0.9)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Churn Log-Odds)")
    ax.set_title(f"Top Global Churn Drivers — Proactive {model_label} (SHAP)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_threshold_and_profit_curve(
    train_sweep_df: pd.DataFrame,
    topk_test_df: pd.DataFrame,
    optimal_threshold: float,
    output_path: Path,
) -> None:
    """Save 2-panel USD threshold profit sweep and Top-K% incremental profit curve."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    ax0 = axes[0]
    ax0.plot(
        train_sweep_df["threshold"],
        train_sweep_df["expected_net_profit_usd"] / 1e3,
        label="Expected Net Profit ($K USD)",
        color="#16a34a",
        linewidth=2.2,
    )
    ax0.plot(
        train_sweep_df["threshold"],
        train_sweep_df["total_investment_usd"] / 1e3,
        label="Total Intervention Spend ($K USD)",
        color="#f59e0b",
        linewidth=1.8,
        linestyle="--",
    )
    ax0.axvline(
        optimal_threshold,
        color="#dc2626",
        linestyle=":",
        linewidth=1.8,
        label=f"Unconstrained Optimal ({optimal_threshold:.2f})",
    )
    ax0.set_xlabel("Probability Threshold")
    ax0.set_ylabel("USD (Thousands)")
    ax0.set_title("Proactive Net Profit & Spend vs Threshold (Train OOF)")
    ax0.legend(loc="best", fontsize=8.5)
    ax0.grid(alpha=0.35)

    ax1 = axes[1]
    k_labels = [f"Top {int(k)}%" for k in topk_test_df["k_pct"]]
    x = np.arange(len(k_labels))
    width = 0.36
    ax1.bar(
        x - width / 2,
        topk_test_df["expected_net_profit_usd"] / 1e3,
        width=width,
        label="Model Top-K Profit",
        color="#2563eb",
    )
    ax1.bar(
        x + width / 2,
        topk_test_df["random_baseline_profit_usd"] / 1e3,
        width=width,
        label="Random Baseline Profit",
        color="#94a3b8",
    )
    y_max = float(max(topk_test_df["expected_net_profit_usd"].max(), 0.0) / 1e3)
    y_offset = max(y_max * 0.02, 0.5)
    for idx, row in topk_test_df.iterrows():
        ax1.text(
            idx - width / 2,
            (row["expected_net_profit_usd"] / 1e3) + y_offset,
            f"{row['lift_vs_random']:.2f}x",
            ha="center",
            fontsize=8,
            color="#1e3a8a",
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(k_labels)
    ax1.set_ylabel("Expected Net Profit ($K USD)")
    ax1.set_title("20% Holdout Test: Budget-Capped Top-K% Profit & Lift (USD)")
    ax1.margins(y=0.18)
    ax1.legend(loc="best", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.35)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_calibration_curve(
    y_train: np.ndarray,
    oof_probs: dict[str, np.ndarray],
    comparison_df: pd.DataFrame,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    selected_method: str,
    output_path: Path,
) -> None:
    """Save reliability curves comparing uncalibrated, sigmoid, isotonic (CV) and final test."""
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")

    brier_map = comparison_df.set_index("calibration_method")["brier_score"].to_dict()
    styles = {
        "uncalibrated": ("#f59e0b", "--"),
        "sigmoid": ("#2563eb", "-"),
        "isotonic": ("#16a34a", "-."),
    }
    for method, (color, ls) in styles.items():
        prob_true, prob_pred = calibration_curve(y_train, oof_probs[method], n_bins=10, strategy="quantile")
        ax.plot(
            prob_pred,
            prob_true,
            marker="o",
            linestyle=ls,
            color=color,
            linewidth=1.8,
            label=f"Train CV {method} (Brier={brier_map[method]:.4f})",
        )

    test_brier = float(brier_score_loss(y_test, test_probs))
    tp_test, pp_test = calibration_curve(y_test, test_probs, n_bins=10, strategy="quantile")
    ax.plot(
        pp_test,
        tp_test,
        marker="s",
        color="#dc2626",
        linewidth=2.0,
        label=f"20% Holdout Test ({selected_method}, Brier={test_brier:.4f})",
    )

    ax.set_xlabel("Mean Predicted Churn Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.set_title("Probability Calibration Reliability Diagram (Proactive)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_proactive_vs_reactive(
    proactive_res: dict[str, Any],
    reactive_res: dict[str, Any],
    output_path: Path,
) -> None:
    """Save side-by-side comparison of Proactive vs Reactive statistical & USD business metrics."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    ax0 = axes[0]
    metric_names = ["ROC-AUC", "PR-AUC", "Brier Score"]
    pro_vals = [
        proactive_res["bundle"]["test_metrics"]["roc_auc"],
        proactive_res["bundle"]["test_metrics"]["pr_auc"],
        proactive_res["bundle"]["test_metrics"]["brier_score"],
    ]
    rea_vals = [
        reactive_res["bundle"]["test_metrics"]["roc_auc"],
        reactive_res["bundle"]["test_metrics"]["pr_auc"],
        reactive_res["bundle"]["test_metrics"]["brier_score"],
    ]
    x = np.arange(len(metric_names))
    w = 0.35
    ax0.bar(x - w / 2, pro_vals, width=w, label="Proactive (No Retention Leakage)", color="#2563eb")
    ax0.bar(x + w / 2, rea_vals, width=w, label="Reactive (Save-Desk Features)", color="#0d9488")
    for idx in range(len(metric_names)):
        ax0.text(idx - w / 2, pro_vals[idx] + 0.012, f"{pro_vals[idx]:.3f}", ha="center", fontsize=8.5)
        ax0.text(idx + w / 2, rea_vals[idx] + 0.012, f"{rea_vals[idx]:.3f}", ha="center", fontsize=8.5)
    ax0.set_xticks(x)
    ax0.set_xticklabels(metric_names)
    ax0.set_ylim(0, 0.85)
    ax0.set_title("20% Holdout Test: Proactive vs Reactive Discrimination")
    ax0.legend(loc="best", fontsize=8.5)
    ax0.grid(axis="y", alpha=0.35)

    ax1 = axes[1]
    pro_pers = proactive_res["persuadables_test_df"].set_index("strategy")["expected_net_profit_usd"] / 1e3
    rea_pers = reactive_res["persuadables_test_df"].set_index("strategy")["expected_net_profit_usd"] / 1e3
    strat_labels = ["Persuadables (+EV in band)", "Top-30% (Ranked)", "Blanket Treat-All (100%)"]
    pro_prof = [float(pro_pers[s]) for s in strat_labels]
    rea_prof = [float(rea_pers[s]) for s in strat_labels]

    x2 = np.arange(len(strat_labels))
    ax1.bar(x2 - w / 2, pro_prof, width=w, label="Proactive ($2 / 25% save)", color="#2563eb")
    ax1.bar(x2 + w / 2, rea_prof, width=w, label="Reactive ($5 / 35% save)", color="#0d9488")
    y_off = max(max([abs(v) for v in (pro_prof + rea_prof)], default=0.0) * 0.02, 0.1)
    for idx in range(len(strat_labels)):
        ax1.text(idx - w / 2, max(pro_prof[idx], 0.0) + y_off, f"${pro_prof[idx]:.0f}K", ha="center", fontsize=8)
        ax1.text(idx + w / 2, max(rea_prof[idx], 0.0) + y_off, f"${rea_prof[idx]:.0f}K", ha="center", fontsize=8)
    ax1.set_xticks(x2)
    ax1.set_xticklabels(["Persuadables\n(0.30-0.75 +EV)", "Top-30%\n(Ranked)", "Blanket\nTreat-All"], fontsize=9)
    ax1.set_ylabel("Expected Net Profit ($K USD)")
    ax1.set_title("20% Holdout Test: Targeting Strategy Profit ($K USD)")
    ax1.margins(y=0.18)
    ax1.legend(loc="best", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.35)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _train_single_mode(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    mode_name: str,
    include_retention_features: bool,
    contact_cost_usd: float,
    success_rate: float,
    n_trials: int,
    cv_splits: int,
) -> dict[str, Any]:
    """Train, tune, benchmark GBDT blend, calibrate, evaluate, and explain one mode."""
    print(f"\n{'=' * 72}")
    print(
        f"TRAINING MODE: {mode_name.upper()} (include_retention_features={include_retention_features}, "
        f"contact=${contact_cost_usd:.2f}, save_rate={success_rate:.0%})"
    )
    print(f"{'=' * 72}")

    y_all = df["Churn"].to_numpy(dtype=int)
    ltv_all = df["LTV"].to_numpy(dtype=float)
    seg_all = df["customer_segment"]
    X_all = prepare_feature_matrix(df, include_retention_features=include_retention_features)

    X_train, y_train = X_all.iloc[train_idx].reset_index(drop=True), y_all[train_idx]
    X_test, y_test = X_all.iloc[test_idx].reset_index(drop=True), y_all[test_idx]
    ltv_train, ltv_test = ltv_all[train_idx], ltv_all[test_idx]
    seg_train = seg_all.iloc[train_idx].reset_index(drop=True)
    seg_test = seg_all.iloc[test_idx].reset_index(drop=True)

    # 1. Optuna tuning for XGBoost, LightGBM, and CatBoost strictly inside 80% train
    #    Optimizes 0.5*ROC-AUC + 0.5*PR-AUC with a shared leak-free fold cache.
    is_smoke = len(X_train) < 1000
    xgb_trials = int(n_trials)
    lgb_trials = min(int(n_trials), N_OPTUNA_TRIALS_LGB) if n_trials < N_OPTUNA_TRIALS_XGB else N_OPTUNA_TRIALS_LGB
    cat_trials = min(int(n_trials), N_OPTUNA_TRIALS_CAT) if n_trials < N_OPTUNA_TRIALS_XGB else N_OPTUNA_TRIALS_CAT

    optuna_fold_cache = _prepare_optuna_fold_cache(
        X_train=X_train,
        y_train=y_train,
        n_splits=cv_splits,
        random_state=RANDOM_STATE,
    )
    best_xgb_params, best_xgb_score = tune_xgboost_optuna(
        X_train=X_train,
        y_train=y_train,
        n_trials=xgb_trials,
        n_splits=cv_splits,
        random_state=RANDOM_STATE,
        fold_cache=optuna_fold_cache,
    )
    best_lgb_params, best_lgb_score = tune_lightgbm_optuna(
        X_train=X_train,
        y_train=y_train,
        n_trials=lgb_trials,
        n_splits=cv_splits,
        random_state=RANDOM_STATE,
        fold_cache=optuna_fold_cache,
    )
    best_cat_params, best_cat_score = tune_catboost_optuna(
        X_train=X_train,
        y_train=y_train,
        n_trials=cat_trials,
        n_splits=cv_splits,
        random_state=RANDOM_STATE,
        fold_cache=optuna_fold_cache,
    )

    if is_smoke:
        best_lgb_params = {**best_lgb_params, "n_estimators": min(int(best_lgb_params.get("n_estimators", 80)), 80), "min_child_samples": min(int(best_lgb_params.get("min_child_samples", 10)), 10)}
        best_cat_params = {**best_cat_params, "iterations": min(int(best_cat_params.get("iterations", 80)), 80)}

    print(f"[{mode_name}] Optuna Best Combined Score (0.5*ROC + 0.5*PR):")
    print(f"  XGBoost ({xgb_trials}t):  {best_xgb_score:.5f} | params={best_xgb_params}")
    print(f"  LightGBM ({lgb_trials}t): {best_lgb_score:.5f} | params={best_lgb_params}")
    print(f"  CatBoost ({cat_trials}t): {best_cat_score:.5f} | params={best_cat_params}")

    # 2. Compare Optuna-XGBoost vs Optuna-LightGBM vs Optuna-CatBoost vs Learned-Weight BlendedGBDT
    model_comparison_df, selected_model_name, winner_oof_raw, learned_weights = compare_gbdt_candidates_cv(
        X_train=X_train,
        y_train=y_train,
        best_xgb_params=best_xgb_params,
        lgb_params=best_lgb_params,
        cat_params=best_cat_params,
        n_splits=cv_splits,
        random_state=RANDOM_STATE,
    )
    print(f"\n=== [{mode_name}] 4-Model GBDT CV Comparison (80% Train) ===")
    print(model_comparison_df.to_string(index=False))
    print(
        f"[{mode_name}] Learned blend weights (XGB, LGB, CAT): "
        f"{tuple(round(w, 4) for w in learned_weights)} | Selected: {selected_model_name}"
    )

    estimator_factory = _build_estimator_factory(
        model_name=selected_model_name,
        best_xgb_params=best_xgb_params,
        lgb_params=best_lgb_params,
        cat_params=best_cat_params,
        random_state=RANDOM_STATE,
        blend_weights=learned_weights,
    )

    # 3. 3-way calibration comparison out-of-fold on winning model's CV probabilities
    cal_comparison_df, oof_probs = compare_calibrations_cv(
        oof_raw_probs=winner_oof_raw,
        y_train=y_train,
        n_splits=cv_splits,
        random_state=RANDOM_STATE,
    )
    selected_cal = select_calibration_method(cal_comparison_df)
    print(f"\n=== [{mode_name}] Calibration Comparison (80% Train OOF) ===")
    print(cal_comparison_df.to_string(index=False))
    print(f"[{mode_name}] Selected calibration: {selected_cal}")

    train_oof_probs = oof_probs[selected_cal]
    train_opt = optimize_threshold(
        y_true=y_train,
        y_pred_proba=train_oof_probs,
        ltv_usd=ltv_train,
        segments=seg_train,
        contact_cost=contact_cost_usd,
        success_rate=success_rate,
    )
    optimal_threshold = float(train_opt["optimal_threshold"])

    cv_metrics = _compute_classification_metrics(
        y_true=y_train,
        probs=train_oof_probs,
        threshold=optimal_threshold,
        ltv_usd=ltv_train,
        segments=seg_train,
        contact_cost_usd=contact_cost_usd,
        success_rate=success_rate,
    )
    topk_train_df = evaluate_topk_targeting(
        y_true=y_train,
        y_pred_proba=train_oof_probs,
        ltv_usd=ltv_train,
        segments=seg_train,
        k_fractions=DEFAULT_TOPK_FRACTIONS,
        contact_cost=contact_cost_usd,
        success_rate=success_rate,
    )
    persuadables_train_df = evaluate_persuadables_targeting(
        y_true=y_train,
        y_pred_proba=train_oof_probs,
        ltv_usd=ltv_train,
        segments=seg_train,
        contact_cost=contact_cost_usd,
        success_rate=success_rate,
        lower_prob=PERSUADABLE_LOWER_PROB,
        upper_prob=PERSUADABLE_UPPER_PROB,
    )

    # 4. Fit frozen final preprocessor (with y_train for TargetEncoder!) & model on 80% train
    preprocessor = build_preprocessor(
        X_train,
        service_area_top_n=SERVICE_AREA_TOP_N,
        scale_numeric=False,
        target_encoder_cv=min(TARGET_ENCODER_CV_SPLITS, cv_splits),
        random_state=RANDOM_STATE,
    )
    X_train_proc = preprocessor.fit_transform(X_train, y_train)
    X_test_proc = preprocessor.transform(X_test)

    spw_train = float((y_train == 0).sum()) / float(max((y_train == 1).sum(), 1))
    base_estimator = estimator_factory(spw_train)
    if selected_cal == "uncalibrated":
        final_model = base_estimator.fit(X_train_proc, y_train)
    else:
        final_model = CalibratedClassifierCV(
            estimator=base_estimator,
            method=selected_cal,
            cv=cv_splits,
        ).fit(X_train_proc, y_train)

    # 5. Single frozen evaluation on 20% held-out test set
    test_probs = final_model.predict_proba(X_test_proc)[:, 1]
    test_metrics = _compute_classification_metrics(
        y_true=y_test,
        probs=test_probs,
        threshold=optimal_threshold,
        ltv_usd=ltv_test,
        segments=seg_test,
        contact_cost_usd=contact_cost_usd,
        success_rate=success_rate,
    )
    topk_test_df = evaluate_topk_targeting(
        y_true=y_test,
        y_pred_proba=test_probs,
        ltv_usd=ltv_test,
        segments=seg_test,
        k_fractions=DEFAULT_TOPK_FRACTIONS,
        contact_cost=contact_cost_usd,
        success_rate=success_rate,
    )
    persuadables_test_df = evaluate_persuadables_targeting(
        y_true=y_test,
        y_pred_proba=test_probs,
        ltv_usd=ltv_test,
        segments=seg_test,
        contact_cost=contact_cost_usd,
        success_rate=success_rate,
        lower_prob=PERSUADABLE_LOWER_PROB,
        upper_prob=PERSUADABLE_UPPER_PROB,
    )

    print(f"\n=== [{mode_name}] 20% Holdout Test Metrics ({selected_model_name}, {selected_cal}) ===")
    print(json.dumps(test_metrics, indent=2))
    print(f"\n=== [{mode_name}] Top-K% Budget-Capped Evaluation (20% Holdout Test, USD) ===")
    print(topk_test_df.to_string(index=False))
    print(f"\n=== [{mode_name}] Persuadables Uplift Targeting vs Blanket (20% Holdout Test, USD) ===")
    print(persuadables_test_df.to_string(index=False))

    # 6. Global SHAP summary & training reference drift profile
    shap_top_df = compute_shap_summary(
        fitted_model=final_model,
        preprocessor=preprocessor,
        X_sample=X_train,
        top_n=10,
        max_rows=min(1500, len(X_train)),
        random_state=RANDOM_STATE,
    )
    print(f"\n=== [{mode_name}] Top-10 Global SHAP Features ===")
    print(shap_top_df.to_string(index=False))

    reference_profile = build_reference_profile(
        X_train_raw=X_train,
        train_probs=train_oof_probs,
        n_bins=DRIFT_N_BINS,
        service_area_top_n=SERVICE_AREA_TOP_N,
    )

    mode_bundle = {
        "mode": mode_name,
        "model_name": selected_model_name,
        "model": final_model,
        "preprocessor": preprocessor,
        "feature_columns": X_train.columns.tolist(),
        "n_transformed_features": int(X_train_proc.shape[1]),
        "include_retention_features": include_retention_features,
        "contact_cost_usd": float(contact_cost_usd),
        "success_rate": float(success_rate),
        "calibration_method": selected_cal,
        "best_params": best_xgb_params,
        "lgb_params": best_lgb_params,
        "cat_params": best_cat_params,
        "blend_weights": list(learned_weights),
        "recommended_topk": RECOMMENDED_TOPK,
        "optimal_threshold": optimal_threshold,
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "model_comparison": model_comparison_df.to_dict(orient="records"),
        "topk_test_summary": topk_test_df.to_dict(orient="records"),
        "persuadables_test_summary": persuadables_test_df.to_dict(orient="records"),
        "shap_top_features": shap_top_df.to_dict(orient="records"),
        "reference_profile": reference_profile,
    }

    mode_metadata = {
        "mode": mode_name,
        "model_name": selected_model_name,
        "include_retention_features": include_retention_features,
        "contact_cost_usd": float(contact_cost_usd),
        "success_rate": float(success_rate),
        "n_raw_features": int(X_train.shape[1]),
        "n_transformed_features": int(X_train_proc.shape[1]),
        "optuna_trials": {"xgboost": xgb_trials, "lightgbm": lgb_trials, "catboost": cat_trials},
        "optuna_best_combined_scores": {
            "xgboost": float(best_xgb_score),
            "lightgbm": float(best_lgb_score),
            "catboost": float(best_cat_score),
        },
        "best_params": best_xgb_params,
        "best_lgb_params": best_lgb_params,
        "best_cat_params": best_cat_params,
        "blend_weights": list(learned_weights),
        "model_comparison": model_comparison_df.to_dict(orient="records"),
        "calibration_comparison": cal_comparison_df.to_dict(orient="records"),
        "calibration_method": selected_cal,
        "recommended_topk": RECOMMENDED_TOPK,
        "optimal_threshold": optimal_threshold,
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "topk_train_oof_summary": topk_train_df.to_dict(orient="records"),
        "topk_test_summary": topk_test_df.to_dict(orient="records"),
        "persuadables_train_oof_summary": persuadables_train_df.to_dict(orient="records"),
        "persuadables_test_summary": persuadables_test_df.to_dict(orient="records"),
        "shap_top_features": shap_top_df.to_dict(orient="records"),
    }

    return {
        "bundle": mode_bundle,
        "metadata": mode_metadata,
        "y_train": y_train,
        "y_test": y_test,
        "oof_probs": oof_probs,
        "cal_comparison_df": cal_comparison_df,
        "train_sweep_df": train_opt["sweep_df"],
        "test_probs": test_probs,
        "shap_top_df": shap_top_df,
        "topk_test_df": topk_test_df,
        "persuadables_test_df": persuadables_test_df,
    }


def run_training_pipeline(
    data_path: str | Path = DATA_PATH,
    n_trials: int = N_OPTUNA_TRIALS,
    cv_splits: int = CALIBRATION_CV_SPLITS,
    artifacts_dir: Path = ARTIFACTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Execute dual-mode (proactive + reactive) Cell2Cell training, ensemble comparison, and export."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = engineer_features(clean_data(load_data(data_path)))
    if max_rows is not None and len(df) > max_rows:
        df, _ = train_test_split(df, train_size=max_rows, stratify=df["Churn"], random_state=RANDOM_STATE)
        df = df.reset_index(drop=True)

    y_all = df["Churn"].to_numpy(dtype=int)
    idx_all = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx_all,
        test_size=TEST_SIZE,
        stratify=y_all,
        random_state=RANDOM_STATE,
    )
    print(
        f"Shared split: train={len(train_idx):,} ({y_all[train_idx].mean():.2%} churn) | "
        f"test={len(test_idx):,} ({y_all[test_idx].mean():.2%} churn)"
    )

    proactive_res = _train_single_mode(
        df=df,
        train_idx=train_idx,
        test_idx=test_idx,
        mode_name="proactive",
        include_retention_features=False,
        contact_cost_usd=CONTACT_COST_USD,
        success_rate=PROACTIVE_OFFER_SUCCESS_RATE,
        n_trials=n_trials,
        cv_splits=cv_splits,
    )
    reactive_res = _train_single_mode(
        df=df,
        train_idx=train_idx,
        test_idx=test_idx,
        mode_name="reactive",
        include_retention_features=True,
        contact_cost_usd=REACTIVE_CONTACT_COST_USD,
        success_rate=REACTIVE_OFFER_SUCCESS_RATE,
        n_trials=n_trials,
        cv_splits=cv_splits,
    )

    _plot_feature_importance(
        proactive_res["shap_top_df"],
        proactive_res["bundle"]["model_name"],
        figures_dir / "feature_importance.png",
    )
    _plot_threshold_and_profit_curve(
        train_sweep_df=proactive_res["train_sweep_df"],
        topk_test_df=proactive_res["topk_test_df"],
        optimal_threshold=proactive_res["bundle"]["optimal_threshold"],
        output_path=figures_dir / "threshold_and_profit_curve.png",
    )
    _plot_calibration_curve(
        y_train=proactive_res["y_train"],
        oof_probs=proactive_res["oof_probs"],
        comparison_df=proactive_res["cal_comparison_df"],
        y_test=proactive_res["y_test"],
        test_probs=proactive_res["test_probs"],
        selected_method=proactive_res["bundle"]["calibration_method"],
        output_path=figures_dir / "calibration_curve.png",
    )
    _plot_proactive_vs_reactive(
        proactive_res=proactive_res,
        reactive_res=reactive_res,
        output_path=figures_dir / "proactive_vs_reactive.png",
    )

    pro_bundle = proactive_res["bundle"]
    unified_bundle = {
        **pro_bundle,
        "currency": CURRENCY_CODE,
        "default_mode": "proactive",
        "modes": {
            "proactive": pro_bundle,
            "reactive": reactive_res["bundle"],
        },
    }
    joblib.dump(unified_bundle, artifacts_dir / "churn_model.joblib")

    metadata = {
        "dataset_path": str(data_path),
        "currency": CURRENCY_CODE,
        "default_mode": "proactive",
        "n_total": int(len(df)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_churn_rate": float(y_all[train_idx].mean()),
        "test_churn_rate": float(y_all[test_idx].mean()),
        **proactive_res["metadata"],
        "modes": {
            "proactive": proactive_res["metadata"],
            "reactive": reactive_res["metadata"],
        },
    }
    with open(artifacts_dir / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return unified_bundle


if __name__ == "__main__":
    run_training_pipeline()
