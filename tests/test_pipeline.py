"""Unit and integration tests for preprocessing, TargetEncoder, BlendedGBDT, cached SHAP, and CV benchmark."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.config import ID_TARGET_AND_DERIVED_COLUMNS, RETENTION_LEAKAGE_COLUMNS
from backend.core.data_loader import clean_data, engineer_features
from backend.models.classifier import (
    _EXPLAINER_CACHE,
    BlendedGBDTClassifier,
    ServiceAreaEncoder,
    ServiceAreaTargetEncoder,
    benchmark_models,
    build_preprocessor,
    explain_single_prediction,
    prepare_feature_matrix,
    warm_shap_explainers,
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
            "InboundCalls": rng.uniform(0.0, 40.0, size=n_rows),
            "OutboundCalls": rng.uniform(0.0, 40.0, size=n_rows),
            "PeakCallsInOut": rng.uniform(0.0, 80.0, size=n_rows),
            "OffPeakCallsInOut": rng.uniform(0.0, 80.0, size=n_rows),
            "PercChangeMinutes": rng.uniform(-50.0, 50.0, size=n_rows),
            "PercChangeRevenues": rng.uniform(-30.0, 30.0, size=n_rows),
            "ActiveSubs": rng.integers(1, 3, size=n_rows),
            "UniqueSubs": rng.integers(1, 5, size=n_rows),
            "CreditRating": rng.choice(credit_ratings, size=n_rows),
            "Occupation": pd.Categorical(rng.choice(occupations, size=n_rows)),
        }
    )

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

    assert X_clean["is_new_customer"].dtype == np.float64
    assert np.isnan(X_clean.loc[3, "is_new_customer"])

    X_with_ret = prepare_feature_matrix(df, include_retention_features=True)
    for col in RETENTION_LEAKAGE_COLUMNS:
        if col in df.columns:
            assert col in X_with_ret.columns
    for col in ID_TARGET_AND_DERIVED_COLUMNS:
        assert col not in X_with_ret.columns


def test_service_area_encoder_and_target_encoder_no_leakage():
    train_df = pd.DataFrame(
        {"ServiceArea": ["AREA_A", "AREA_A", "AREA_B", "AREA_C", np.nan] * 4}
    )
    y_train = np.array([1, 1, 0, 0, 1] * 4)
    test_df = pd.DataFrame(
        {"ServiceArea": ["AREA_A", "UNSEEN_ONLY_IN_TEST", np.nan, "  "]}
    )

    enc = ServiceAreaEncoder(top_n=2).fit(train_df)
    assert enc.top_areas_ == ["AREA_A", "AREA_B"]
    assert "UNSEEN_ONLY_IN_TEST" not in enc.freq_map_

    out = enc.transform(test_df)
    names = enc.get_feature_names_out()
    assert out.shape == (4, len(names))
    assert out[0, 0] == pytest.approx(0.4)
    assert out[1, 0] == pytest.approx(0.0)
    assert out[2, 1] == pytest.approx(1.0)
    assert out[3, 1] == pytest.approx(1.0)

    # TargetEncoder must map unseen test areas to training prior without NaN
    te = ServiceAreaTargetEncoder(cv_splits=3)
    tr_te = te.fit_transform(train_df[["ServiceArea"]], y_train)
    te_out = te.transform(test_df[["ServiceArea"]])
    assert tr_te.shape == (20, 1)
    assert te_out.shape == (4, 1)
    assert te.get_feature_names_out().tolist() == ["ServiceArea_target_enc"]
    assert te_out[1, 0] == pytest.approx(float(y_train.mean()), abs=1e-4)


def test_build_preprocessor_imputation_indicators_and_no_train_test_leakage():
    df = _make_synthetic_cell2cell(n_rows=60)
    X = prepare_feature_matrix(df, include_retention_features=False)
    y = df["Churn"].to_numpy(dtype=int)
    X_train, X_test = X.iloc[:45].copy(), X.iloc[45:].copy()
    y_train = y[:45]

    X_test.loc[X_test.index[0], "MonthlyRevenue"] = 999_999.0

    prep_scaled = build_preprocessor(X_train, service_area_top_n=3, scale_numeric=True, target_encoder_cv=3)
    X_tr_mat = prep_scaled.fit_transform(X_train, y_train)
    X_te_mat = prep_scaled.transform(X_test)

    feat_names = prep_scaled.get_feature_names_out()
    assert X_tr_mat.shape[1] == len(feat_names)
    assert X_te_mat.shape[1] == len(feat_names)
    assert "ServiceArea_target_enc" in feat_names
    assert not np.isnan(X_tr_mat).any()
    assert not np.isnan(X_te_mat).any()
    assert any(str(name).startswith("missingindicator_") for name in feat_names)

    prep_unscaled = build_preprocessor(X_train, service_area_top_n=3, scale_numeric=False, target_encoder_cv=3)
    prep_unscaled.fit(X_train, y_train)
    num_imputer = prep_unscaled.named_transformers_["num"].named_steps["imputer"]
    rev_idx = X_train.select_dtypes(include=[np.number]).columns.tolist().index("MonthlyRevenue")
    assert num_imputer.statistics_[rev_idx] == pytest.approx(X_train["MonthlyRevenue"].median())


def test_blended_gbdt_calibration_and_cached_shap():
    df = _make_synthetic_cell2cell(n_rows=100)
    X = prepare_feature_matrix(df, include_retention_features=False)
    y = df["Churn"].to_numpy(dtype=int)

    prep = build_preprocessor(X, service_area_top_n=3, scale_numeric=False, target_encoder_cv=3)
    X_proc = prep.fit_transform(X, y)

    blend = BlendedGBDTClassifier(
        xgb_params={"n_estimators": 20, "max_depth": 3},
        lgb_params={"n_estimators": 20, "min_child_samples": 10},
        cat_params={"iterations": 20, "depth": 3},
        weights=(0.5, 0.3, 0.2),
    )
    cal_blend = CalibratedClassifierCV(estimator=blend, method="sigmoid", cv=2).fit(X_proc, y)
    probs = cal_blend.predict_proba(X_proc)[:, 1]
    assert probs.shape == (100,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    warmed_fast = warm_shap_explainers(cal_blend, max_folds=1)
    assert warmed_fast == 3  # fold 0 x 3 GBDT models
    warmed_all = warm_shap_explainers(cal_blend, max_folds=None)
    assert warmed_all == 6  # 2 folds x 3 GBDT models
    for cc in cal_blend.calibrated_classifiers_:
        for sub_est in cc.estimator.estimators_:
            assert (id(sub_est), type(sub_est).__name__) in _EXPLAINER_CACHE

    drivers = explain_single_prediction((cal_blend, prep), df.iloc[[0]], top_n=5, fast_single_fold=True)
    assert len(drivers) == 5
    assert all(np.isfinite(d["shap_value"]) for d in drivers)

    # Zero weight on one model works cleanly
    blend_zero = BlendedGBDTClassifier(
        xgb_params={"n_estimators": 10, "max_depth": 2},
        lgb_params={"n_estimators": 10, "min_child_samples": 10},
        cat_params={"iterations": 10, "depth": 2},
        weights=(0.7, 0.3, 0.0),
    ).fit(X_proc, y)
    assert blend_zero.weights_.tolist() == pytest.approx([0.7, 0.3, 0.0])
    z_drivers = explain_single_prediction((blend_zero, prep), df.iloc[[0]], top_n=3, fast_single_fold=True)
    assert len(z_drivers) == 3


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
    assert len(summary) == 4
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
        "expected_net_profit_usd",
        "roi",
        "fit_time_s",
    }
    assert expected_cols.issubset(summary.columns)

    for model_name in ["LogisticRegression", "LightGBM"]:
        for cal_state in ["uncalibrated", "calibrated"]:
            probs = res["oof_predictions"][model_name][cal_state]
            assert probs.shape == (120,)
            assert np.all((probs >= 0.0) & (probs <= 1.0))
