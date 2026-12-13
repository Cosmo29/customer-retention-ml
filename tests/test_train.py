"""Tests for Top-K & Persuadables targeting, drift reference profile, SHAP, and dual-mode training."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.core.data_loader import clean_data, engineer_features, load_data
from backend.models.classifier import (
    build_reference_profile,
    explain_single_prediction,
    prepare_feature_matrix,
)
from backend.utils.business_metrics import evaluate_topk_targeting
from scripts.train import (
    _precision_auc_score,
    learn_blend_weights,
    run_training_pipeline,
    tune_catboost_optuna,
    tune_lightgbm_optuna,
)


def test_evaluate_topk_targeting_ranking_and_blanket_identity():
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    probs = np.array([0.95, 0.85, 0.75, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.05])
    ltv_usd = np.array([300.0] * 10)

    topk_df = evaluate_topk_targeting(
        y_true=y_true,
        y_pred_proba=probs,
        ltv_usd=ltv_usd,
        k_fractions=(0.10, 0.30, 0.50, 1.0),
    )

    assert len(topk_df) == 4
    row_30 = topk_df.loc[topk_df["k_fraction"] == 0.30].iloc[0]
    assert row_30["customers_targeted"] == 3
    assert row_30["churners_captured"] == 3
    assert row_30["recall_at_k"] == pytest.approx(1.0)
    assert row_30["precision_at_k"] == pytest.approx(1.0)
    assert row_30["lift_vs_random"] == pytest.approx(10.0 / 3.0)
    assert row_30["incremental_profit_vs_random_usd"] > 0.0

    row_100 = topk_df.loc[topk_df["k_fraction"] == 1.0].iloc[0]
    assert row_100["customers_targeted"] == 10
    assert row_100["lift_vs_random"] == pytest.approx(1.0)
    assert row_100["incremental_profit_vs_random_usd"] == pytest.approx(0.0)


def test_build_reference_profile_structure_and_json_serializable():
    df = engineer_features(clean_data(load_data("data/cell2celltrain.csv").head(100)))
    X = prepare_feature_matrix(df, include_retention_features=False)
    probs = np.linspace(0.05, 0.85, len(X))

    profile = build_reference_profile(X_train_raw=X, train_probs=probs, n_bins=10)
    assert profile["n_rows"] == 100
    assert "MonthlyRevenue" in profile["numeric"]
    assert {"mean", "std", "median", "p05", "p95", "missing_rate", "bin_edges", "bin_proportions"}.issubset(
        profile["numeric"]["MonthlyRevenue"].keys()
    )
    assert "ServiceArea" in profile["categorical"]
    assert "top_areas" in profile["categorical"]["ServiceArea"]
    assert sum(profile["train_probs"]["bin_proportions"]) == pytest.approx(1.0)
    json.dumps(profile, allow_nan=False)


def test_dual_mode_training_pipeline_smoke_and_shap(tmp_path: Path):
    artifacts_dir = tmp_path / "artifacts"
    figures_dir = tmp_path / "figures"

    run_training_pipeline(
        data_path="data/cell2celltrain.csv",
        n_trials=2,
        cv_splits=2,
        artifacts_dir=artifacts_dir,
        figures_dir=figures_dir,
        max_rows=200,
    )

    model_path = artifacts_dir / "churn_model.joblib"
    meta_path = artifacts_dir / "training_metadata.json"
    assert model_path.exists()
    assert meta_path.exists()
    assert (figures_dir / "feature_importance.png").exists()
    assert (figures_dir / "threshold_and_profit_curve.png").exists()
    assert (figures_dir / "calibration_curve.png").exists()
    assert (figures_dir / "proactive_vs_reactive.png").exists()

    reloaded = joblib.load(model_path)
    assert reloaded["currency"] == "USD"
    assert reloaded["default_mode"] == "proactive"
    assert set(reloaded["modes"].keys()) == {"proactive", "reactive"}

    expected_mode_keys = {
        "mode",
        "model_name",
        "model",
        "preprocessor",
        "feature_columns",
        "include_retention_features",
        "contact_cost_usd",
        "success_rate",
        "calibration_method",
        "best_params",
        "model_comparison",
        "recommended_topk",
        "optimal_threshold",
        "cv_metrics",
        "test_metrics",
        "topk_test_summary",
        "persuadables_test_summary",
        "shap_top_features",
        "reference_profile",
    }
    assert expected_mode_keys.issubset(reloaded["modes"]["proactive"].keys())
    assert expected_mode_keys.issubset(reloaded["modes"]["reactive"].keys())
    assert len(reloaded["modes"]["proactive"]["model_comparison"]) == 4
    assert len(reloaded["modes"]["proactive"]["blend_weights"]) == 3
    assert sum(reloaded["modes"]["proactive"]["blend_weights"]) == pytest.approx(1.0)
    assert reloaded["modes"]["proactive"]["include_retention_features"] is False
    assert reloaded["modes"]["reactive"]["include_retention_features"] is True
    meta_loaded = json.loads(meta_path.read_text(encoding="utf-8"))
    assert set(meta_loaded["modes"]["proactive"]["optuna_best_combined_scores"].keys()) == {
        "xgboost",
        "lightgbm",
        "catboost",
    }
    assert len(reloaded["shap_top_features"]) == 10
    assert len(reloaded["topk_test_summary"]) == 5
    assert len(reloaded["persuadables_test_summary"]) == 6

    # Verify cached warm_shap_explainers + explain_single_prediction on both modes
    from backend.models.classifier import warm_shap_explainers

    assert warm_shap_explainers(reloaded) >= 2
    raw_sample = engineer_features(clean_data(load_data("data/cell2celltrain.csv").head(1))).copy()
    raw_sample.loc[0, "ServiceArea"] = "UNSEEN_AREA_XYZ"
    raw_sample.loc[0, "HandsetPrice"] = np.nan
    raw_sample.loc[0, "MonthlyRevenue"] = np.nan

    for mode_key in ("proactive", "reactive"):
        explanations = explain_single_prediction(reloaded["modes"][mode_key], raw_sample, top_n=5)
        assert len(explanations) == 5
        for item in explanations:
            assert set(item.keys()) == {"feature", "value", "shap_value", "direction"}
            assert item["direction"] in {"increases_churn", "decreases_churn"}
            assert np.isfinite(item["shap_value"])


def test_learn_blend_weights_and_lgb_cat_optuna():
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, size=120)
    p_xgb = np.clip(0.2 + 0.5 * y_true + rng.normal(0, 0.15, size=120), 0.01, 0.99)
    p_lgb = np.clip(0.2 + 0.5 * y_true + rng.normal(0, 0.15, size=120), 0.01, 0.99)
    p_cat = np.clip(0.2 + 0.2 * y_true + rng.normal(0, 0.25, size=120), 0.01, 0.99)

    weights = learn_blend_weights(p_xgb, p_lgb, p_cat, y_true)
    assert len(weights) == 3
    assert all(w >= 0.0 for w in weights)
    assert sum(weights) == pytest.approx(1.0)
    blend_score = _precision_auc_score(y_true, weights[0] * p_xgb + weights[1] * p_lgb + weights[2] * p_cat)
    assert blend_score >= max(
        _precision_auc_score(y_true, p_xgb),
        _precision_auc_score(y_true, p_lgb),
        _precision_auc_score(y_true, p_cat),
    ) - 1e-12

    df = engineer_features(clean_data(load_data("data/cell2celltrain.csv").head(120)))
    X = prepare_feature_matrix(df, include_retention_features=False)
    y = df["Churn"].to_numpy(dtype=int)

    lgb_params, lgb_score = tune_lightgbm_optuna(X, y, n_trials=2, n_splits=2, random_state=42)
    cat_params, cat_score = tune_catboost_optuna(X, y, n_trials=2, n_splits=2, random_state=42)
    assert "num_leaves" in lgb_params and 0.0 <= lgb_score <= 1.0
    assert "depth" in cat_params and 0.0 <= cat_score <= 1.0
