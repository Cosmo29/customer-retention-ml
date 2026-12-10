"""Unit and integration tests for preprocessing, ServiceAreaEncoder, calibration, and CV benchmark."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.config import ID_TARGET_AND_DERIVED_COLUMNS, RETENTION_LEAKAGE_COLUMNS
from backend.core.data_loader import clean_data, engineer_features
from backend.models.classifier import (
    ServiceAreaEncoder,
    benchmark_models,
    build_preprocessor,
    prepare_feature_matrix,
)


def _make_synthetic_cell2cell(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic Cell2Cell dataset for fast pipeline and CV tests."""
    rng = np.random.default_rng(seed)
    areas = np.array(["SEAPOR503", "PITHOM412", "OKCTUL918", "MILMIL414", "SANMCA210", None], dtype=object)
    credit_ratings = np.array(["1-Highest", "3-Good", "4-Medium"], dtype=object)
    occupations = np.array(["Professional", "Other", "Crafts"], dtype=object)

    months = rng.integers(6, 61, size=n_rows)
    revenue = np.round(rng.uniform(15.0, 150.0, size=n_rows), 2)
    minutes = np.round(rng.uniform(0.0, 1200.0, size=n_rows), 1)
    care_calls = np.round(rng.uniform(0.0, 10.0, size=n_rows), 1)
    dropped_blocked = np.round(rng.uniform(0.0, 30.0, size=n_rows), 1)
    ret_calls = rng.choice([0, 0, 0, 1], size=n_rows)
    ret_accepted = np.where(ret_calls > 0, rng.choice([0, 1], size=n_rows), 0)
    made_ret = np.where(ret_calls > 0, "Yes", "No")

    # Correlated synthetic churn signal so models learn non-trivial separation
    logit = -1.2 + 0.15 * care_calls - 0.02 * months + 0.8 * (ret_calls > 0)
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(n_rows) < prob, "Yes", "No")

    handset_price = rng.choice(["Unknown", "30", "80", "150"], size=n_rows)

    raw = pd.DataFrame(
        {
            "CustomerID": np.arange(1, n_rows + 1),
            "Churn": churn,
            "MonthlyRevenue": revenue,
            "MonthlyMinutes": minutes,
            "TotalRecurringCharge": revenue * 0.85,
            "CustomerCareCalls": care_calls,
            "DroppedCalls": dropped_blocked * 0.6,
            "BlockedCalls": dropped_blocked * 0.4,
            "DroppedBlockedCalls": dropped_blocked,
            "MonthsInService": months,
            "CurrentEquipmentDays": rng.integers(10, 1500, size=n_rows).astype(float),
            "HandsetPrice": handset_price,
            "ServiceArea": rng.choice(areas, size=n_rows),
            "RetentionCalls": ret_calls,
            "RetentionOffersAccepted": ret_accepted,
            "MadeCallToRetentionTeam": made_ret,
            "OverageMinutes": rng.uniform(0.0, 50.0, size=n_rows),
            "CreditRating": rng.choice(credit_ratings, size=n_rows),
            "Occupation": pd.Categorical(rng.choice(occupations, size=n_rows)),
        }
    )

    # Inject NaNs to verify missingness indicator and zero-leakage imputation
    raw.loc[0, "MonthlyRevenue"] = np.nan
    raw.loc[1, "CurrentEquipmentDays"] = np.nan
    raw.loc[2, "CreditRating"] = np.nan
    raw.loc[3, "MonthsInService"] = np.nan
    return engineer_features(clean_data(raw))


def test_prepare_feature_matrix_drops_leakage_and_normalizes_nullable_dtypes():
    df = _make_synthetic_cell2cell(n_rows=40)
    assert pd.api.types.is_extension_array_dtype(df["is_new_customer"].dtype)

    X_clean = prepare_feature_matrix(df, include_retention_features=False)
    for col in ID_TARGET_AND_DERIVED_COLUMNS + RETENTION_LEAKAGE_COLUMNS:
        assert col not in X_clean.columns

    # Nullable Int64 column with pd.NA must become float64 with np.nan
    assert X_clean["is_new_customer"].dtype == np.float64
    assert np.isnan(X_clean.loc[3, "is_new_customer"])

    X_with_ret = prepare_feature_matrix(df, include_retention_features=True)
    for col in RETENTION_LEAKAGE_COLUMNS:
        if col in df.columns:
            assert col in X_with_ret.columns
    for col in ID_TARGET_AND_DERIVED_COLUMNS:
        assert col not in X_with_ret.columns


def test_service_area_encoder_no_leakage_unseen_and_missing():
    train_df = pd.DataFrame(
        {"ServiceArea": ["AREA_A", "AREA_A", "AREA_B", "AREA_C", np.nan]}
    )
    test_df = pd.DataFrame(
        {"ServiceArea": ["AREA_A", "UNSEEN_ONLY_IN_TEST", np.nan, "  "]}
    )

    enc = ServiceAreaEncoder(top_n=2).fit(train_df)
    assert enc.top_areas_ == ["AREA_A", "AREA_B"]
    assert "UNSEEN_ONLY_IN_TEST" not in enc.freq_map_

    out = enc.transform(test_df)
    names = enc.get_feature_names_out()
    assert out.shape == (4, len(names))
    assert names[0] == "ServiceArea_freq"
    assert names[1] == "ServiceArea_missing"

    # Row 0: AREA_A (freq 2/5=0.4, not missing)
    assert out[0, 0] == pytest.approx(0.4)
    assert out[0, 1] == pytest.approx(0.0)

    # Row 1: unseen area (freq=0.0, not missing, bucketed as Other)
    assert out[1, 0] == pytest.approx(0.0)
    assert out[1, 1] == pytest.approx(0.0)

    # Row 2 & 3: missing/blank (freq=0.0, missing=1.0)
    assert out[2, 0] == pytest.approx(0.0)
    assert out[2, 1] == pytest.approx(1.0)
    assert out[3, 0] == pytest.approx(0.0)
    assert out[3, 1] == pytest.approx(1.0)


def test_build_preprocessor_imputation_indicators_and_no_train_test_leakage():
    df = _make_synthetic_cell2cell(n_rows=50)
    X = prepare_feature_matrix(df, include_retention_features=False)
    X_train, X_test = X.iloc[:40].copy(), X.iloc[40:].copy()

    # Extreme outlier in X_test must NOT affect training median or scaler statistics
    X_test.loc[X_test.index[0], "MonthlyRevenue"] = 999_999.0

    prep_scaled = build_preprocessor(X_train, service_area_top_n=3, scale_numeric=True)
    X_tr_mat = prep_scaled.fit_transform(X_train)
    X_te_mat = prep_scaled.transform(X_test)

    feat_names = prep_scaled.get_feature_names_out()
    assert X_tr_mat.shape[1] == len(feat_names)
    assert X_te_mat.shape[1] == len(feat_names)
    assert not np.isnan(X_tr_mat).any()
    assert not np.isnan(X_te_mat).any()
    assert any(str(name).startswith("missingindicator_") for name in feat_names)

    # Confirm train median was unaffected by test outlier
    prep_unscaled = build_preprocessor(X_train, service_area_top_n=3, scale_numeric=False)
    prep_unscaled.fit(X_train)
    num_imputer = prep_unscaled.named_transformers_["num"].named_steps["imputer"]
    rev_idx = X_train.select_dtypes(include=[np.number]).columns.tolist().index("MonthlyRevenue")
    assert num_imputer.statistics_[rev_idx] == pytest.approx(X_train["MonthlyRevenue"].median())


def test_benchmark_models_runs_with_calibration_and_business_metrics():
    df = _make_synthetic_cell2cell(n_rows=120)
    res = benchmark_models(
        df,
        include_retention_features=False,
        n_splits=2,
        model_names=["LogisticRegression", "LightGBM"],
        calibration_cv=2,
    )

    summary = res["summary"]
    assert len(summary) == 4  # 2 models x (uncalibrated + isotonic)
    expected_cols = {
        "model",
        "calibration",
        "roc_auc",
        "pr_auc",
        "brier_score",
        "recall_050",
        "precision_050",
        "f1_050",
        "optimal_threshold",
        "recall_opt",
        "precision_opt",
        "f1_opt",
        "expected_net_profit_inr",
        "roi",
        "fit_time_s",
    }
    assert expected_cols.issubset(summary.columns)

    for model_name in ["LogisticRegression", "LightGBM"]:
        for cal_state in ["uncalibrated", "calibrated"]:
            probs = res["oof_predictions"][model_name][cal_state]
            assert probs.shape == (120,)
            assert np.all((probs >= 0.0) & (probs <= 1.0))
