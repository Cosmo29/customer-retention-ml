"""Tests for Top-K targeting, reference drift profiling, SHAP explanations, and training pipeline."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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
from scripts.train import run_training_pipeline


def test_evaluate_topk_targeting_ranking_and_blanket_identity():
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    probs = np.array([0.95, 0.85, 0.75, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.05])
    ltv = np.array([15_000.0] * 10)

    topk_df = evaluate_topk_targeting(
        y_true=y_true,
        y_pred_proba=probs,
        ltv=ltv,
        k_fractions=(0.10, 0.30, 0.50, 1.0),
    )

    assert len(topk_df) == 4
    # Top 30% = top 3 customers -> captures all 3 churners
    row_30 = topk_df.loc[topk_df["k_fraction"] == 0.30].iloc[0]
    assert row_30["customers_targeted"] == 3
    assert row_30["churners_captured"] == 3
    assert row_30["recall_at_k"] == pytest.approx(1.0)
    assert row_30["precision_at_k"] == pytest.approx(1.0)
    assert row_30["lift_vs_random"] == pytest.approx(10.0 / 3.0)
    assert row_30["incremental_profit_vs_random"] > 0.0

    # K = 1.0 (Blanket Treat-All) must have incremental_profit_vs_random == 0 and lift == 1
    row_100 = topk_df.loc[topk_df["k_fraction"] == 1.0].iloc[0]
    assert row_100["customers_targeted"] == 10
    assert row_100["lift_vs_random"] == pytest.approx(1.0)
    assert row_100["incremental_profit_vs_random"] == pytest.approx(0.0)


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
    # Must serialize cleanly to JSON without NaN/Inf failures
    json.dumps(profile, allow_nan=False)


def test_training_pipeline_smoke_artifacts_and_single_shap_explanation(tmp_path: Path):
    artifacts_dir = tmp_path / "artifacts"
    figures_dir = tmp_path / "figures"

    bundle = run_training_pipeline(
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

    reloaded = joblib.load(model_path)
    expected_keys = {
        "model",
        "preprocessor",
        "feature_columns",
        "include_retention_features",
        "calibration_method",
        "best_params",
        "recommended_topk",
        "optimal_threshold",
        "cv_metrics",
        "test_metrics",
        "topk_test_summary",
        "shap_top_features",
        "reference_profile",
    }
    assert expected_keys.issubset(reloaded.keys())
    assert len(reloaded["shap_top_features"]) == 10
    assert len(reloaded["topk_test_summary"]) == 5

    # Verify explain_single_prediction on an unseen ServiceArea + missing values row
    raw_sample = engineer_features(clean_data(load_data("data/cell2celltrain.csv").head(1))).copy()
    raw_sample.loc[0, "ServiceArea"] = "UNSEEN_AREA_XYZ"
    raw_sample.loc[0, "HandsetPrice"] = np.nan
    raw_sample.loc[0, "MonthlyRevenue"] = np.nan

    explanations = explain_single_prediction(reloaded, raw_sample, top_n=5)
    assert len(explanations) == 5
    for item in explanations:
        assert set(item.keys()) == {"feature", "value", "shap_value", "direction"}
        assert item["direction"] in {"increases_churn", "decreases_churn"}
        assert np.isfinite(item["shap_value"])
