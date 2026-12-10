"""Production training pipeline for Cell2Cell churn prediction.

Workflow:
1. Load & validate Cell2Cell data -> clean -> engineer features (zero leakage).
2. Unbiased stratified 80/20 train/test split (40,837 train / 10,210 test).
3. Optuna XGBoost hyperparameter tuning (5-fold StratifiedKFold on 80% train only).
4. 3-way calibration comparison (uncalibrated vs sigmoid vs isotonic on 80% train CV).
5. Final model training on 80% train + single frozen evaluation on 20% held-out test set.
6. Top-K% budget-capped targeting evaluation & unconstrained profit threshold sweep.
7. Global SHAP TreeExplainer feature importance + training drift reference profile.
8. Save joblib bundle, JSON metadata, and 3 diagnostic figures.

Run: .venv\\Scripts\\python.exe scripts/train.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import (
    CALIBRATION_CV_SPLITS,
    CONTACT_COST_INR,
    DATA_PATH,
    DEFAULT_TOPK_FRACTIONS,
    DRIFT_N_BINS,
    N_OPTUNA_TRIALS,
    OFFER_SUCCESS_RATE,
    OPTUNA_CV_SPLITS,
    RANDOM_STATE,
    RECOMMENDED_TOPK,
    SERVICE_AREA_TOP_N,
    TEST_SIZE,
)
from backend.core.data_loader import clean_data, engineer_features, load_data
from backend.models.classifier import (
    build_preprocessor,
    build_reference_profile,
    compute_shap_summary,
    prepare_feature_matrix,
)
from backend.utils.business_metrics import (
    calculate_business_impact,
    evaluate_topk_targeting,
    optimize_threshold,
)

ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "docs" / "figures"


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


def tune_xgboost_optuna(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_trials: int = N_OPTUNA_TRIALS,
    n_splits: int = OPTUNA_CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Any], float]:
    """Tune XGBoost hyperparameters with Optuna using StratifiedKFold CV strictly inside X_train."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(skf.split(X_train, y_train))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 450, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
        fold_aucs: list[float] = []
        for step_idx, (tr_idx, val_idx) in enumerate(splits):
            X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
            X_val, y_val = X_train.iloc[val_idx], y_train[val_idx]

            spw = float((y_tr == 0).sum()) / float(max((y_tr == 1).sum(), 1))
            pipe = Pipeline(
                [
                    ("preprocessor", build_preprocessor(X_tr, service_area_top_n=SERVICE_AREA_TOP_N, scale_numeric=False)),
                    ("model", _make_xgb_estimator(params, scale_pos_weight=spw, random_state=random_state)),
                ]
            )
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict_proba(X_val)[:, 1]
            fold_aucs.append(float(roc_auc_score(y_val, preds)))
            trial.report(float(np.mean(fold_aucs)), step=step_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_aucs))

    sampler = optuna.samplers.TPESampler(seed=random_state)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params), float(study.best_value)


def compare_calibrations_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    best_params: dict[str, Any],
    n_splits: int = CALIBRATION_CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run 5-fold CV comparing uncalibrated, sigmoid, and isotonic calibration on X_train."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(skf.split(X_train, y_train))

    methods = ["uncalibrated", "sigmoid", "isotonic"]
    oof_probs: dict[str, np.ndarray] = {m: np.zeros(len(X_train), dtype=float) for m in methods}
    fit_times: dict[str, float] = {m: 0.0 for m in methods}

    for tr_idx, val_idx in splits:
        X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
        X_val = X_train.iloc[val_idx]
        spw = float((y_tr == 0).sum()) / float(max((y_tr == 1).sum(), 1))

        base_pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor(X_tr, service_area_top_n=SERVICE_AREA_TOP_N, scale_numeric=False)),
                ("model", _make_xgb_estimator(best_params, scale_pos_weight=spw, random_state=random_state)),
            ]
        )

        # Uncalibrated
        t0 = time.perf_counter()
        uncal = clone(base_pipe)
        uncal.fit(X_tr, y_tr)
        fit_times["uncalibrated"] += time.perf_counter() - t0
        oof_probs["uncalibrated"][val_idx] = uncal.predict_proba(X_val)[:, 1]

        # Sigmoid & Isotonic
        for cal_method in ("sigmoid", "isotonic"):
            t1 = time.perf_counter()
            cal_clf = CalibratedClassifierCV(
                estimator=clone(base_pipe),
                method=cal_method,
                cv=n_splits,
            )
            cal_clf.fit(X_tr, y_tr)
            fit_times[cal_method] += time.perf_counter() - t1
            oof_probs[cal_method][val_idx] = cal_clf.predict_proba(X_val)[:, 1]

    rows = []
    for method in methods:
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

    comparison_df = pd.DataFrame(rows)
    return comparison_df, oof_probs


def select_calibration_method(comparison_df: pd.DataFrame) -> str:
    """Select calibration method with lowest Brier score that preserves ranking ROC-AUC."""
    by_method = comparison_df.set_index("calibration_method")
    min_brier = float(by_method["brier_score"].min())

    # Prefer sigmoid if it achieves near-minimum Brier (within 0.002) while preserving higher ROC-AUC
    calibrated = by_method.loc[[m for m in ("sigmoid", "isotonic") if m in by_method.index]]
    if not calibrated.empty:
        near_min = calibrated[calibrated["brier_score"] <= min_brier + 0.002]
        if "sigmoid" in near_min.index and "isotonic" in near_min.index:
            if float(near_min.loc["sigmoid", "roc_auc"]) >= float(near_min.loc["isotonic", "roc_auc"]):
                return "sigmoid"
        return str(calibrated["brier_score"].idxmin())

    return str(by_method["brier_score"].idxmin())


def _compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    ltv: np.ndarray,
    segments: pd.Series | None,
) -> dict[str, Any]:
    """Compute statistical and business metrics at threshold 0.50 and at chosen threshold."""
    preds_050 = (probs >= 0.50).astype(int)
    preds_opt = (probs >= threshold).astype(int)
    impact_opt = calculate_business_impact(
        y_true=y_true,
        y_pred=preds_opt,
        ltv=ltv,
        segments=segments,
        contact_cost=CONTACT_COST_INR,
        success_rate=OFFER_SUCCESS_RATE,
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
        "expected_net_profit_inr": float(impact_opt["expected_net_profit"]),
        "roi_at_threshold": float(impact_opt["roi"]),
        "total_investment_inr": float(impact_opt["total_investment"]),
        "gross_saved_inr": float(impact_opt["gross_saved_value"]),
    }


def _plot_feature_importance(shap_df: pd.DataFrame, output_path: Path) -> None:
    """Save horizontal bar chart of Top-N global SHAP feature importances."""
    plot_df = shap_df.sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#ef4444" if val > 0 else "#2563eb" for val in plot_df["mean_shap"]]
    ax.barh(plot_df["feature"], plot_df["mean_abs_shap"], color=colors, alpha=0.9)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Churn Log-Odds)")
    ax.set_title("Top Global Churn Drivers (XGBoost TreeExplainer SHAP)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_threshold_and_profit_curve(
    train_sweep_df: pd.DataFrame,
    topk_test_df: pd.DataFrame,
    optimal_threshold: float,
    output_path: Path,
) -> None:
    """Save 2-panel threshold profit sweep and Top-K% incremental profit curve."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: threshold sweep on 80% train OOF
    ax0 = axes[0]
    ax0.plot(
        train_sweep_df["threshold"],
        train_sweep_df["expected_net_profit"] / 1e6,
        label="Expected Net Profit (M INR)",
        color="#16a34a",
        linewidth=2.2,
    )
    ax0.plot(
        train_sweep_df["threshold"],
        train_sweep_df["total_investment"] / 1e6,
        label="Total Intervention Spend (M INR)",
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
    ax0.set_ylabel("INR (Millions)")
    ax0.set_title("Unconstrained Profit & Spend vs Threshold (Train OOF)")
    ax0.legend(loc="best", fontsize=8.5)
    ax0.grid(alpha=0.35)

    # Right: Top-K% budget-capped targeting on 20% test set
    ax1 = axes[1]
    k_labels = [f"Top {int(k)}%" for k in topk_test_df["k_pct"]]
    x = np.arange(len(k_labels))
    width = 0.36
    ax1.bar(
        x - width / 2,
        topk_test_df["expected_net_profit"] / 1e6,
        width=width,
        label="Model Top-K Profit",
        color="#2563eb",
    )
    ax1.bar(
        x + width / 2,
        topk_test_df["random_baseline_profit"] / 1e6,
        width=width,
        label="Random Baseline Profit",
        color="#94a3b8",
    )
    y_max = float(max(topk_test_df["expected_net_profit"].max(), 0.0) / 1e6)
    y_offset = max(y_max * 0.02, 0.005)
    for idx, row in topk_test_df.iterrows():
        ax1.text(
            idx - width / 2,
            (row["expected_net_profit"] / 1e6) + y_offset,
            f"{row['lift_vs_random']:.2f}x",
            ha="center",
            fontsize=8,
            color="#1e3a8a",
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(k_labels)
    ax1.set_ylabel("Expected Net Profit (M INR)")
    ax1.set_title("20% Holdout Test: Budget-Capped Top-K% Profit & Lift")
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
    ax.set_title("Probability Calibration Reliability Diagram")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_training_pipeline(
    data_path: str | Path = DATA_PATH,
    n_trials: int = N_OPTUNA_TRIALS,
    cv_splits: int = CALIBRATION_CV_SPLITS,
    artifacts_dir: Path = ARTIFACTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Execute the full unbiased Step 3 training, tuning, calibration, SHAP, and artifact export pipeline."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = engineer_features(clean_data(load_data(data_path)))
    if max_rows is not None and len(df) > max_rows:
        df, _ = train_test_split(df, train_size=max_rows, stratify=df["Churn"], random_state=RANDOM_STATE)
        df = df.reset_index(drop=True)

    y_all = df["Churn"].to_numpy(dtype=int)
    ltv_all = df["LTV"].to_numpy(dtype=float)
    seg_all = df["customer_segment"]
    X_all = prepare_feature_matrix(df, include_retention_features=False)

    idx_all = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx_all,
        test_size=TEST_SIZE,
        stratify=y_all,
        random_state=RANDOM_STATE,
    )

    X_train, y_train = X_all.iloc[train_idx].reset_index(drop=True), y_all[train_idx]
    X_test, y_test = X_all.iloc[test_idx].reset_index(drop=True), y_all[test_idx]
    ltv_train, ltv_test = ltv_all[train_idx], ltv_all[test_idx]
    seg_train = seg_all.iloc[train_idx].reset_index(drop=True)
    seg_test = seg_all.iloc[test_idx].reset_index(drop=True)

    print(f"Dataset split: train={len(X_train):,} ({y_train.mean():.2%} churn) | test={len(X_test):,} ({y_test.mean():.2%} churn)")

    # 1. Optuna hyperparameter search strictly on 80% train
    best_params, best_optuna_auc = tune_xgboost_optuna(
        X_train=X_train,
        y_train=y_train,
        n_trials=n_trials,
        n_splits=cv_splits,
        random_state=RANDOM_STATE,
    )
    print(f"\nOptuna Best ROC-AUC (5-fold Train CV): {best_optuna_auc:.5f}")
    print(f"Best Params: {best_params}")

    # 2. 3-way calibration comparison on 80% train
    cal_comparison_df, oof_probs = compare_calibrations_cv(
        X_train=X_train,
        y_train=y_train,
        best_params=best_params,
        n_splits=cv_splits,
        random_state=RANDOM_STATE,
    )
    selected_cal = select_calibration_method(cal_comparison_df)
    print("\n=== Calibration Comparison (80% Train 5-Fold OOF) ===")
    print(cal_comparison_df.to_string(index=False))
    print(f"Selected calibration method: {selected_cal}")

    train_oof_probs = oof_probs[selected_cal]
    train_opt = optimize_threshold(
        y_true=y_train,
        y_pred_proba=train_oof_probs,
        ltv=ltv_train,
        segments=seg_train,
        contact_cost=CONTACT_COST_INR,
        success_rate=OFFER_SUCCESS_RATE,
    )
    optimal_threshold = float(train_opt["optimal_threshold"])

    cv_metrics = _compute_classification_metrics(
        y_true=y_train,
        probs=train_oof_probs,
        threshold=optimal_threshold,
        ltv=ltv_train,
        segments=seg_train,
    )
    topk_train_df = evaluate_topk_targeting(
        y_true=y_train,
        y_pred_proba=train_oof_probs,
        ltv=ltv_train,
        segments=seg_train,
        k_fractions=DEFAULT_TOPK_FRACTIONS,
        contact_cost=CONTACT_COST_INR,
        success_rate=OFFER_SUCCESS_RATE,
    )

    # 3. Fit frozen final preprocessor & model on full 80% train
    preprocessor = build_preprocessor(X_train, service_area_top_n=SERVICE_AREA_TOP_N, scale_numeric=False)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    spw_train = float((y_train == 0).sum()) / float(max((y_train == 1).sum(), 1))
    base_estimator = _make_xgb_estimator(best_params, scale_pos_weight=spw_train, random_state=RANDOM_STATE)
    if selected_cal == "uncalibrated":
        final_model = base_estimator.fit(X_train_proc, y_train)
    else:
        final_model = CalibratedClassifierCV(
            estimator=base_estimator,
            method=selected_cal,
            cv=cv_splits,
        ).fit(X_train_proc, y_train)

    # 4. Single frozen evaluation on 20% held-out test set
    test_probs = final_model.predict_proba(X_test_proc)[:, 1]
    test_metrics = _compute_classification_metrics(
        y_true=y_test,
        probs=test_probs,
        threshold=optimal_threshold,
        ltv=ltv_test,
        segments=seg_test,
    )
    topk_test_df = evaluate_topk_targeting(
        y_true=y_test,
        y_pred_proba=test_probs,
        ltv=ltv_test,
        segments=seg_test,
        k_fractions=DEFAULT_TOPK_FRACTIONS,
        contact_cost=CONTACT_COST_INR,
        success_rate=OFFER_SUCCESS_RATE,
    )

    print("\n=== 20% Holdout Test Metrics ===")
    print(json.dumps(test_metrics, indent=2))
    print("\n=== Top-K% Budget-Capped Evaluation (20% Holdout Test) ===")
    print(topk_test_df.to_string(index=False))

    # 5. Global SHAP summary & training reference drift profile
    shap_top_df = compute_shap_summary(
        fitted_model=final_model,
        preprocessor=preprocessor,
        X_sample=X_train,
        top_n=10,
        max_rows=min(2000, len(X_train)),
        random_state=RANDOM_STATE,
    )
    print("\n=== Top-10 Global SHAP Features ===")
    print(shap_top_df.to_string(index=False))

    reference_profile = build_reference_profile(
        X_train_raw=X_train,
        train_probs=train_oof_probs,
        n_bins=DRIFT_N_BINS,
        service_area_top_n=SERVICE_AREA_TOP_N,
    )

    # 6. Export figures
    _plot_feature_importance(shap_top_df, figures_dir / "feature_importance.png")
    _plot_threshold_and_profit_curve(
        train_sweep_df=train_opt["sweep_df"],
        topk_test_df=topk_test_df,
        optimal_threshold=optimal_threshold,
        output_path=figures_dir / "threshold_and_profit_curve.png",
    )
    _plot_calibration_curve(
        y_train=y_train,
        oof_probs=oof_probs,
        comparison_df=cal_comparison_df,
        y_test=y_test,
        test_probs=test_probs,
        selected_method=selected_cal,
        output_path=figures_dir / "calibration_curve.png",
    )

    # 7. Save model bundle & metadata JSON
    topk_test_records = topk_test_df.to_dict(orient="records")
    topk_train_records = topk_train_df.to_dict(orient="records")
    shap_records = shap_top_df.to_dict(orient="records")

    bundle = {
        "model": final_model,
        "preprocessor": preprocessor,
        "feature_columns": X_train.columns.tolist(),
        "include_retention_features": False,
        "calibration_method": selected_cal,
        "best_params": best_params,
        "recommended_topk": RECOMMENDED_TOPK,
        "optimal_threshold": optimal_threshold,
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "topk_test_summary": topk_test_records,
        "shap_top_features": shap_records,
        "reference_profile": reference_profile,
    }
    joblib.dump(bundle, artifacts_dir / "churn_model.joblib")

    metadata = {
        "dataset_path": str(data_path),
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_churn_rate": float(y_train.mean()),
        "test_churn_rate": float(y_test.mean()),
        "n_raw_features": int(X_train.shape[1]),
        "n_transformed_features": int(X_train_proc.shape[1]),
        "include_retention_features": False,
        "optuna_n_trials": int(n_trials),
        "optuna_best_cv_roc_auc": best_optuna_auc,
        "best_params": best_params,
        "calibration_comparison": cal_comparison_df.to_dict(orient="records"),
        "calibration_method": selected_cal,
        "recommended_topk": RECOMMENDED_TOPK,
        "optimal_threshold": optimal_threshold,
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "topk_train_oof_summary": topk_train_records,
        "topk_test_summary": topk_test_records,
        "shap_top_features": shap_records,
    }
    with open(artifacts_dir / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return bundle


if __name__ == "__main__":
    run_training_pipeline()
