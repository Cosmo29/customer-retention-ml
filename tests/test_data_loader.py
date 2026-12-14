"""Unit and integration tests for Cell2Cell data loading, validation, cleaning, and profiling."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.config import CUSTOMER_LTV_MONTHS, DATA_PATH, GROSS_MARGIN, REQUIRED_COLUMNS
from backend.core.data_loader import (
    clean_data,
    engineer_features,
    load_data,
    prepare_inference_df,
    profile_dataset,
    validate_raw_data,
)


def _make_sample_raw_df() -> pd.DataFrame:
    """Create a minimal valid raw Cell2Cell-like DataFrame for unit tests."""
    return pd.DataFrame(
        {
            "CustomerID": [101, 102, 103, 104, 105],
            "Churn": ["Yes", "No", "No", "Yes", "No"],
            "MonthlyRevenue": [-6.17, 50.0, 65.0, 250.0, np.nan],
            "MonthlyMinutes": [0.0, 200.0, 400.0, 1000.0, np.nan],
            "TotalRecurringCharge": [0.0, 45.0, 60.0, 120.0, 50.0],
            "CustomerCareCalls": [2.0, 0.0, 4.0, 6.0, 1.0],
            "DroppedCalls": [0.0, 1.0, 2.0, 10.0, 0.0],
            "BlockedCalls": [0.0, 1.0, 2.0, 5.0, 0.0],
            "DroppedBlockedCalls": [0.0, 2.0, 4.0, 15.0, np.nan],
            "MonthsInService": [6, 12, 24, 48, 10],
            "CurrentEquipmentDays": [-5.0, 365.25, 730.5, 1095.75, np.nan],
            "HandsetPrice": ["Unknown", "30", "80", "200", "Unknown"],
            "ServiceArea": ["SEAPOR503", "PITHOM412", "OKCTUL918", np.nan, "MILMIL414"],
            "RetentionCalls": [1, 0, 2, 1, 0],
            "RetentionOffersAccepted": [0, 0, 1, 1, 0],
            "MadeCallToRetentionTeam": ["Yes", "No", "Yes", "Yes", "No"],
            "OverageMinutes": [0.0, 10.0, 0.0, 50.0, 0.0],
            "AgeHH1": [30.0, np.nan, 45.0, 55.0, 40.0],
            "InboundCalls": [0.0, 10.0, 20.0, 100.0, np.nan],
            "OutboundCalls": [0.0, 9.0, 19.0, 99.0, 10.0],
            "PeakCallsInOut": [10.0, 20.0, 40.0, 80.0, np.nan],
            "OffPeakCallsInOut": [4.0, 9.0, 19.0, 39.0, 10.0],
            "PercChangeRevenues": [5.0, -2.0, 10.0, -5.0, np.nan],
            "PercChangeMinutes": [-10.0, 2.0, -20.0, 10.0, 0.0],
            "ActiveSubs": [1, 1, 2, 1, np.nan],
            "UniqueSubs": [0, 1, 4, 2, 2],
        }
    )


def test_default_data_path_and_load_real_dataset():
    assert DATA_PATH == "data/cell2celltrain.csv"
    df = load_data()
    assert df.shape == (51047, 58)
    assert set(REQUIRED_COLUMNS).issubset(df.columns)


def test_validate_raw_data_passes_on_valid_sample():
    raw = _make_sample_raw_df()
    validated = validate_raw_data(raw)
    assert validated is raw


def test_validate_raw_data_raises_on_empty_dataframe():
    empty = pd.DataFrame(columns=REQUIRED_COLUMNS)
    with pytest.raises(ValueError, match="empty"):
        validate_raw_data(empty)


def test_validate_raw_data_raises_on_missing_columns():
    raw = _make_sample_raw_df().drop(columns=["MonthlyRevenue", "RetentionCalls"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_raw_data(raw)


def test_validate_raw_data_raises_on_invalid_churn_values():
    raw = _make_sample_raw_df()
    raw.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Invalid 'Churn' values"):
        validate_raw_data(raw)


def test_validate_raw_data_raises_on_missing_churn():
    raw = _make_sample_raw_df()
    raw.loc[1, "Churn"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        validate_raw_data(raw)


def test_clean_data_coercion_and_zero_leakage():
    raw = _make_sample_raw_df()
    cleaned = clean_data(raw)

    assert cleaned["Churn"].tolist() == [1, 0, 0, 1, 0]
    assert pd.api.types.is_integer_dtype(cleaned["Churn"])

    # HandsetPrice "Unknown" becomes NaN numeric; numeric values parse cleanly
    assert pd.api.types.is_numeric_dtype(cleaned["HandsetPrice"])
    assert pd.isna(cleaned.loc[0, "HandsetPrice"])
    assert pd.isna(cleaned.loc[4, "HandsetPrice"])
    assert cleaned.loc[1, "HandsetPrice"] == pytest.approx(30.0)
    assert cleaned.loc[3, "HandsetPrice"] == pytest.approx(200.0)

    # Zero-leakage: existing NaNs must NOT be imputed before train/test split
    assert pd.isna(cleaned.loc[4, "MonthlyRevenue"])
    assert pd.isna(cleaned.loc[4, "MonthlyMinutes"])
    assert pd.isna(cleaned.loc[4, "CurrentEquipmentDays"])
    assert pd.isna(cleaned.loc[1, "AgeHH1"])
    assert pd.isna(cleaned.loc[3, "ServiceArea"])


def test_engineer_features_segments_and_edge_cases():
    cleaned = clean_data(_make_sample_raw_df())
    featured = engineer_features(cleaned)

    # Segment bins: [-inf, 50, 80, inf]
    assert featured.loc[0, "customer_segment"] == "Low-Value"   # negative MonthlyRevenue (-6.17)
    assert featured.loc[1, "customer_segment"] == "Low-Value"   # boundary 50.0
    assert featured.loc[2, "customer_segment"] == "Medium-Value"  # 65.0
    assert featured.loc[3, "customer_segment"] == "High-Value"  # >200 MonthlyRevenue (250.0)
    assert pd.isna(featured.loc[4, "customer_segment"])         # NaN preserved (zero leakage)

    # LTV_gross and margin-adjusted LTV in USD
    expected_gross_2 = 65.0 * CUSTOMER_LTV_MONTHS
    expected_margin_2 = expected_gross_2 * GROSS_MARGIN
    assert featured.loc[2, "LTV_gross"] == pytest.approx(expected_gross_2)
    assert featured.loc[2, "LTV"] == pytest.approx(expected_margin_2)
    assert pd.isna(featured.loc[4, "LTV"])

    # Engineered domain features
    assert featured.loc[0, "drop_block_rate"] == pytest.approx(0.0)  # MonthlyMinutes == 0 -> 0.0
    assert featured.loc[2, "drop_block_rate"] == pytest.approx(4.0 / 400.0)
    assert pd.isna(featured.loc[4, "drop_block_rate"])  # NaNs preserved

    assert featured.loc[0, "equipment_age_years"] == pytest.approx(0.0)  # -5 clipped to 0
    assert featured.loc[1, "equipment_age_years"] == pytest.approx(1.0)
    assert pd.isna(featured.loc[4, "equipment_age_years"])

    assert featured.loc[2, "care_call_rate"] == pytest.approx(4.0 / 24.0)
    assert featured.loc[0, "has_handset_price"] == 0
    assert featured.loc[1, "has_handset_price"] == 1
    assert featured.loc[0, "made_retention_call"] == 1
    assert featured.loc[1, "made_retention_call"] == 0

    # New behavioral & billing shock features (preserving NaNs)
    assert featured.loc[2, "recurring_vs_total_rev"] == pytest.approx(65.0 - 60.0)
    assert pd.isna(featured.loc[4, "recurring_vs_total_rev"])
    assert featured.loc[1, "inbound_outbound_ratio"] == pytest.approx(10.0 / 10.0)
    assert pd.isna(featured.loc[4, "inbound_outbound_ratio"])
    assert featured.loc[2, "peak_offpeak_ratio"] == pytest.approx(40.0 / 20.0)
    assert pd.isna(featured.loc[4, "peak_offpeak_ratio"])
    assert featured.loc[0, "equipment_to_tenure_ratio"] == pytest.approx(0.0)
    assert featured.loc[1, "equipment_to_tenure_ratio"] == pytest.approx(365.25 / (12 * 30.0))
    assert pd.isna(featured.loc[4, "equipment_to_tenure_ratio"])
    assert featured.loc[0, "calls_per_minute"] == pytest.approx(0.0)
    assert featured.loc[1, "calls_per_minute"] == pytest.approx(19.0 / 200.0)
    assert pd.isna(featured.loc[4, "calls_per_minute"])

    # Higher-signal trend, household activity & non-linear driver interactions
    assert featured.loc[2, "revenue_vs_minutes_trend"] == pytest.approx(30.0)  # 10 - (-20)
    assert pd.isna(featured.loc[4, "revenue_vs_minutes_trend"])
    assert featured.loc[0, "active_sub_ratio"] == pytest.approx(0.0)  # UniqueSubs == 0 -> 0.0
    assert featured.loc[2, "active_sub_ratio"] == pytest.approx(0.5)
    assert pd.isna(featured.loc[4, "active_sub_ratio"])
    assert featured.loc[0, "overage_to_recurring_ratio"] == pytest.approx(0.0)  # TotalRecurringCharge == 0 -> 0.0
    assert featured.loc[1, "overage_to_recurring_ratio"] == pytest.approx(10.0 / 45.0)
    assert featured.loc[0, "equipment_x_tenure_log"] == pytest.approx(0.0)  # -5 clipped -> log1p(0)=0
    assert featured.loc[1, "equipment_x_tenure_log"] == pytest.approx(np.log1p(365.25) * np.log1p(12.0))
    assert pd.isna(featured.loc[4, "equipment_x_tenure_log"])

    # EDA-verified continuous domain ratios & scale-normalized trend divergence
    assert featured.loc[2, "trend_divergence_scaled"] == pytest.approx((10.0 / 40.0) - (-20.0 / 258.0))
    assert pd.isna(featured.loc[4, "trend_divergence_scaled"])
    assert featured.loc[0, "minutes_per_recurring_dollar"] == pytest.approx(0.0)
    assert featured.loc[1, "minutes_per_recurring_dollar"] == pytest.approx(200.0 / 45.0)
    assert pd.isna(featured.loc[4, "minutes_per_recurring_dollar"])
    assert pd.isna(featured.loc[0, "handset_to_rev_ratio"])  # "Unknown" HandsetPrice -> NaN
    assert featured.loc[1, "handset_to_rev_ratio"] == pytest.approx(30.0 / 50.0)
    assert featured.loc[1, "care_per_drop_ratio"] == pytest.approx(0.0 / 3.0)
    assert featured.loc[2, "care_per_drop_ratio"] == pytest.approx(4.0 / 5.0)
    assert pd.isna(featured.loc[4, "care_per_drop_ratio"])
    assert featured.loc[1, "offpeak_call_share"] == pytest.approx(9.0 / 29.0)
    assert pd.isna(featured.loc[4, "offpeak_call_share"])


def test_prepare_inference_df_handles_new_behavioral_features_when_sparse():
    feature_cols = [
        "MonthlyRevenue",
        "recurring_vs_total_rev",
        "inbound_outbound_ratio",
        "peak_offpeak_ratio",
        "equipment_to_tenure_ratio",
        "calls_per_minute",
        "revenue_vs_minutes_trend",
        "active_sub_ratio",
        "overage_to_recurring_ratio",
        "equipment_x_tenure_log",
        "trend_divergence_scaled",
        "minutes_per_recurring_dollar",
        "handset_to_rev_ratio",
        "care_per_drop_ratio",
        "offpeak_call_share",
        "ServiceArea",
    ]
    sparse_record = [{"MonthlyRevenue": 60.0, "TotalRecurringCharge": 45.0, "MonthsInService": 12, "CurrentEquipmentDays": 360}]
    aligned = prepare_inference_df(sparse_record, feature_cols)
    assert aligned.loc[0, "recurring_vs_total_rev"] == pytest.approx(15.0)
    assert aligned.loc[0, "equipment_to_tenure_ratio"] == pytest.approx(1.0)
    assert aligned.loc[0, "equipment_x_tenure_log"] == pytest.approx(np.log1p(360.0) * np.log1p(12.0))
    for col in (
        "inbound_outbound_ratio",
        "peak_offpeak_ratio",
        "calls_per_minute",
        "revenue_vs_minutes_trend",
        "active_sub_ratio",
        "overage_to_recurring_ratio",
        "trend_divergence_scaled",
        "minutes_per_recurring_dollar",
        "handset_to_rev_ratio",
        "care_per_drop_ratio",
        "offpeak_call_share",
    ):
        assert aligned[col].dtype == np.float64
        assert pd.isna(aligned.loc[0, col])


def test_profile_dataset_summary_structure():
    raw = _make_sample_raw_df()
    profile = profile_dataset(raw)

    assert profile["row_count"] == 5
    assert profile["duplicate_customer_ids"] == 0
    assert profile["churn_rate"] == pytest.approx(2 / 5)
    assert profile["service_area_unique_count"] == 4
    assert profile["handset_price_unknown_count"] == 2
    assert set(profile["numeric_quantiles"].keys()) == {
        "MonthlyRevenue",
        "MonthsInService",
        "CustomerCareCalls",
    }
    # RetentionCalls > 0 in rows 0, 2, 3 (3 rows); accepted > 0 in rows 2, 3 (2 rows)
    ret_metrics = profile["retention_offer_metrics"]
    assert ret_metrics["retention_calls_gt_0_count"] == 3
    assert ret_metrics["customers_accepted_offer_count"] == 2
    assert ret_metrics["empirical_offer_acceptance_rate_customer"] == pytest.approx(2 / 3)
    assert ret_metrics["empirical_offer_acceptance_rate_per_call"] == pytest.approx(2 / 4)

    team_stats = profile["made_call_to_retention_team"]["by_group"]
    assert team_stats["Yes"]["count"] == 3
    assert team_stats["Yes"]["churn_rate"] == pytest.approx(2 / 3)
    assert team_stats["No"]["count"] == 2
    assert team_stats["No"]["churn_rate"] == pytest.approx(0.0)
