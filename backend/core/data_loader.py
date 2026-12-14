"""Data loading, schema validation, cleaning, feature engineering, and profiling for Cell2Cell."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from backend.config import (
        CUSTOMER_LTV_MONTHS,
        DATA_PATH,
        GROSS_MARGIN,
        REQUIRED_COLUMNS,
        RETENTION_PCT_HIGH,
        RETENTION_PCT_LOW,
        RETENTION_PCT_MID,
        ROOT_DIR,
        SEGMENT_BINS,
        SEGMENT_LABELS,
        VALID_CHURN_VALUES,
    )
except ImportError:  # When backend/ is directly on sys.path
    from config import (
        CUSTOMER_LTV_MONTHS,
        DATA_PATH,
        GROSS_MARGIN,
        REQUIRED_COLUMNS,
        RETENTION_PCT_HIGH,
        RETENTION_PCT_LOW,
        RETENTION_PCT_MID,
        ROOT_DIR,
        SEGMENT_BINS,
        SEGMENT_LABELS,
        VALID_CHURN_VALUES,
    )

NUMERIC_COERCE_COLUMNS = [
    "CustomerID",
    "MonthlyRevenue",
    "MonthlyMinutes",
    "TotalRecurringCharge",
    "DirectorAssistedCalls",
    "OverageMinutes",
    "RoamingCalls",
    "PercChangeMinutes",
    "PercChangeRevenues",
    "DroppedCalls",
    "BlockedCalls",
    "UnansweredCalls",
    "CustomerCareCalls",
    "ThreewayCalls",
    "ReceivedCalls",
    "OutboundCalls",
    "InboundCalls",
    "PeakCallsInOut",
    "OffPeakCallsInOut",
    "DroppedBlockedCalls",
    "CallForwardingCalls",
    "CallWaitingCalls",
    "MonthsInService",
    "UniqueSubs",
    "ActiveSubs",
    "Handsets",
    "HandsetModels",
    "CurrentEquipmentDays",
    "AgeHH1",
    "AgeHH2",
    "RetentionCalls",
    "RetentionOffersAccepted",
    "ReferralsMadeBySubscriber",
    "IncomeGroup",
    "AdjustmentsToCreditRating",
    "HandsetPrice",
]


def _resolve_data_path(data_path: str | Path) -> Path:
    """Resolve dataset path relative to CWD or repository root."""
    path = Path(data_path)
    if path.exists():
        return path
    root_candidate = ROOT_DIR / path
    if root_candidate.exists():
        return root_candidate
    return path


def _churn_to_binary(series: pd.Series) -> pd.Series:
    """Convert raw Yes/No or numeric 0/1 Churn series into integer 0/1."""
    if pd.api.types.is_numeric_dtype(series):
        unique_vals = set(series.dropna().unique())
        if not unique_vals.issubset({0, 1}):
            raise ValueError(f"Numeric 'Churn' contains invalid values: {sorted(unique_vals)}")
        if series.isna().any():
            raise ValueError("Column 'Churn' contains missing values.")
        return series.astype(int)

    mapped = series.astype(str).str.strip().map({"Yes": 1, "No": 0})
    if mapped.isna().any() or series.isna().any():
        bad_vals = sorted(set(series[series.isna() | mapped.isna()].astype(str).unique()))
        raise ValueError(f"Column 'Churn' contains invalid or missing values: {bad_vals}")
    return mapped.astype(int)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two series while returning 0.0 for zero denominator and preserving NaNs."""
    both_valid = numerator.notna() & denominator.notna()
    result = pd.Series(np.nan, index=numerator.index, dtype=float)
    pos_mask = both_valid & (denominator > 0)
    zero_mask = both_valid & (denominator == 0)
    result.loc[pos_mask] = numerator.loc[pos_mask] / denominator.loc[pos_mask]
    result.loc[zero_mask] = 0.0
    return result


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw Cell2Cell schema and target values before cleaning."""
    if df.empty:
        raise ValueError("Raw dataset is empty.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    churn_series = df["Churn"]
    if churn_series.isna().any():
        raise ValueError("Column 'Churn' contains missing values.")

    unique_churn = set(churn_series.astype(str).str.strip().unique())
    invalid_churn = unique_churn - VALID_CHURN_VALUES
    if invalid_churn:
        raise ValueError(
            f"Invalid 'Churn' values found: {sorted(invalid_churn)}. "
            f"Expected values in {sorted(VALID_CHURN_VALUES)}."
        )

    return df


def load_data(data_path: str | Path = DATA_PATH, validate: bool = True) -> pd.DataFrame:
    """Load the Cell2Cell churn dataset and optionally validate its raw schema."""
    resolved = _resolve_data_path(data_path)
    df = pd.read_csv(resolved)
    if validate:
        validate_raw_data(df)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Cell2Cell data while preserving all NaNs for in-pipeline imputation."""
    df = df.copy()

    df["Churn"] = _churn_to_binary(df["Churn"])

    for col in NUMERIC_COERCE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _get_numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Safely extract a numeric series, returning NaNs if column is absent."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific telecom churn and business LTV features without imputing NaNs."""
    df = df.copy()

    monthly_rev = _get_numeric_col(df, "MonthlyRevenue")
    total_recurring = _get_numeric_col(df, "TotalRecurringCharge")
    months_in_service = _get_numeric_col(df, "MonthsInService")
    care_calls = _get_numeric_col(df, "CustomerCareCalls")
    monthly_minutes = _get_numeric_col(df, "MonthlyMinutes")
    dropped_blocked = _get_numeric_col(df, "DroppedBlockedCalls")
    equipment_days = _get_numeric_col(df, "CurrentEquipmentDays")
    inbound_calls = _get_numeric_col(df, "InboundCalls")
    outbound_calls = _get_numeric_col(df, "OutboundCalls")
    peak_calls = _get_numeric_col(df, "PeakCallsInOut")
    offpeak_calls = _get_numeric_col(df, "OffPeakCallsInOut")
    perc_change_rev = _get_numeric_col(df, "PercChangeRevenues")
    perc_change_min = _get_numeric_col(df, "PercChangeMinutes")
    active_subs = _get_numeric_col(df, "ActiveSubs")
    unique_subs = _get_numeric_col(df, "UniqueSubs")
    overage_minutes = _get_numeric_col(df, "OverageMinutes")
    handset_price = _get_numeric_col(df, "HandsetPrice")

    # Gross revenue LTV and margin-adjusted LTV in USD
    df["LTV_gross"] = monthly_rev * CUSTOMER_LTV_MONTHS
    df["LTV"] = df["LTV_gross"] * GROSS_MARGIN

    # Open-ended bins handle negative adjustments and high-revenue (>200 USD) customers
    df["customer_segment"] = pd.cut(
        monthly_rev,
        bins=SEGMENT_BINS,
        labels=SEGMENT_LABELS,
        include_lowest=True,
    )

    df["care_call_rate"] = care_calls / months_in_service.clip(lower=1)
    df["drop_block_rate"] = _safe_divide(dropped_blocked, monthly_minutes)
    df["revenue_per_minute"] = _safe_divide(monthly_rev, monthly_minutes)
    df["equipment_age_years"] = equipment_days.clip(lower=0) / 365.25
    df["is_new_customer"] = (months_in_service < 12).astype("Int64").where(months_in_service.notna(), pd.NA)

    # Richer behavioral & billing shock ratios (preserve NaNs for in-pipeline imputation)
    df["recurring_vs_total_rev"] = monthly_rev - total_recurring
    df["inbound_outbound_ratio"] = _safe_divide(inbound_calls, outbound_calls + 1.0)
    df["peak_offpeak_ratio"] = _safe_divide(peak_calls, offpeak_calls + 1.0)
    df["equipment_to_tenure_ratio"] = equipment_days.clip(lower=0) / (months_in_service.clip(lower=1) * 30.0)
    df["calls_per_minute"] = _safe_divide(inbound_calls + outbound_calls, monthly_minutes)

    # Higher-signal Cell2Cell trend, household activity & non-linear driver interactions
    df["revenue_vs_minutes_trend"] = perc_change_rev - perc_change_min
    df["active_sub_ratio"] = _safe_divide(active_subs, unique_subs)
    df["overage_to_recurring_ratio"] = _safe_divide(overage_minutes, total_recurring)
    df["equipment_x_tenure_log"] = np.log1p(equipment_days.clip(lower=0)) * np.log1p(
        months_in_service.clip(lower=0)
    )

    # EDA-verified continuous domain ratios & scale-normalized trend divergence
    df["trend_divergence_scaled"] = (perc_change_rev / 40.0) - (perc_change_min / 258.0)
    df["minutes_per_recurring_dollar"] = _safe_divide(monthly_minutes, total_recurring.clip(lower=0))
    df["handset_to_rev_ratio"] = _safe_divide(handset_price, monthly_rev.clip(lower=1.0))
    df["care_per_drop_ratio"] = _safe_divide(care_calls, dropped_blocked.clip(lower=0) + 1.0)
    df["offpeak_call_share"] = _safe_divide(
        offpeak_calls.clip(lower=0),
        peak_calls.clip(lower=0) + offpeak_calls.clip(lower=0),
    )

    if "OverageMinutes" in df.columns:
        overage = pd.to_numeric(df["OverageMinutes"], errors="coerce")
        df["overage_ratio"] = _safe_divide(overage, monthly_minutes)

    if "HandsetPrice" in df.columns:
        df["has_handset_price"] = handset_price.notna().astype(int)

    if "MadeCallToRetentionTeam" in df.columns:
        df["made_retention_call"] = (
            df["MadeCallToRetentionTeam"].astype(str).str.strip() == "Yes"
        ).astype(int)

    return df


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a structured data quality and business profile for Cell2Cell."""
    churn_binary = _churn_to_binary(df["Churn"])
    missing_counts = df.isnull().sum()
    non_zero_missing = {col: int(cnt) for col, cnt in missing_counts.items() if cnt > 0}

    quantile_cols = ["MonthlyRevenue", "MonthsInService", "CustomerCareCalls"]
    numeric_quantiles: dict[str, dict[str, float | int]] = {}
    for col in quantile_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        valid = series.dropna()
        numeric_quantiles[col] = {
            "count": int(valid.shape[0]),
            "missing": int(series.isna().sum()),
            "min": float(valid.min()) if not valid.empty else float("nan"),
            "p05": float(valid.quantile(0.05)) if not valid.empty else float("nan"),
            "p25": float(valid.quantile(0.25)) if not valid.empty else float("nan"),
            "p50": float(valid.quantile(0.50)) if not valid.empty else float("nan"),
            "p75": float(valid.quantile(0.75)) if not valid.empty else float("nan"),
            "p95": float(valid.quantile(0.95)) if not valid.empty else float("nan"),
            "max": float(valid.max()) if not valid.empty else float("nan"),
            "mean": float(valid.mean()) if not valid.empty else float("nan"),
            "std": float(valid.std()) if not valid.empty else float("nan"),
            "negative_count": int((valid < 0).sum()),
            "zero_count": int((valid == 0).sum()),
        }

    ret_calls = pd.to_numeric(df["RetentionCalls"], errors="coerce")
    ret_accepted = pd.to_numeric(df["RetentionOffersAccepted"], errors="coerce")
    called_mask = ret_calls > 0
    called_count = int(called_mask.sum())
    accepted_customer_count = int((called_mask & (ret_accepted > 0)).sum())
    total_ret_calls = float(ret_calls[called_mask].sum())
    total_ret_accepted = float(ret_accepted[called_mask].sum())

    made_call = df["MadeCallToRetentionTeam"].astype(str).str.strip()
    retention_team_stats: dict[str, dict[str, float | int]] = {}
    for label, group_idx in df.groupby(made_call, dropna=False).groups.items():
        grp_churn = churn_binary.loc[group_idx]
        retention_team_stats[str(label)] = {
            "count": int(len(grp_churn)),
            "churn_count": int(grp_churn.sum()),
            "churn_rate": float(grp_churn.mean()),
        }

    made_call_flag = (made_call == "Yes").astype(float)
    retention_churn_corr = (
        float(made_call_flag.corr(churn_binary.astype(float)))
        if made_call_flag.std() > 0 and churn_binary.std() > 0
        else 0.0
    )

    handset_unknown_count = (
        int((df["HandsetPrice"].astype(str).str.strip() == "Unknown").sum())
        if "HandsetPrice" in df.columns
        else 0
    )

    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "duplicate_customer_ids": int(df["CustomerID"].duplicated().sum()),
        "churn_rate": float(churn_binary.mean()),
        "churn_counts": {
            "churned": int((churn_binary == 1).sum()),
            "retained": int((churn_binary == 0).sum()),
        },
        "total_missing_cells": int(missing_counts.sum()),
        "missing_value_counts": non_zero_missing,
        "handset_price_unknown_count": handset_unknown_count,
        "numeric_quantiles": numeric_quantiles,
        "service_area_unique_count": int(df["ServiceArea"].nunique(dropna=True)),
        "retention_offer_metrics": {
            "retention_calls_gt_0_count": called_count,
            "customers_accepted_offer_count": accepted_customer_count,
            "empirical_offer_acceptance_rate_customer": (
                float(accepted_customer_count / called_count) if called_count > 0 else 0.0
            ),
            "empirical_offer_acceptance_rate_per_call": (
                float(total_ret_accepted / total_ret_calls) if total_ret_calls > 0 else 0.0
            ),
        },
        "made_call_to_retention_team": {
            "by_group": retention_team_stats,
            "churn_correlation": retention_churn_corr,
        },
    }


def get_customer_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate customer segment distribution."""
    segment_stats = (
        df.groupby("customer_segment", observed=False)
        .agg(
            Count=("CustomerID", "count"),
            Avg_Monthly_Revenue=("MonthlyRevenue", "mean"),
            Avg_LTV=("LTV", "mean"),
            Churn_Rate=("Churn", "mean"),
        )
        .round(2)
    )
    segment_stats.columns = ["Count", "Avg Monthly Revenue", "Avg LTV", "Churn Rate"]
    return segment_stats


def calculate_churn_rate(df: pd.DataFrame) -> dict[str, int | float]:
    """Calculate overall churn statistics."""
    total = len(df)
    churned = int(_churn_to_binary(df["Churn"]).sum())
    return {
        "total_customers": total,
        "churned_customers": churned,
        "retained_customers": total - churned,
        "churn_rate": churned / total if total > 0 else 0.0,
    }


def calculate_retention_offers(df: pd.DataFrame) -> dict[str, int]:
    """Calculate retention offers as percentage of segment LTV."""
    avg_ltv = df.groupby("customer_segment", observed=False)["LTV"].mean()
    return {
        "Low-Value": round(avg_ltv["Low-Value"] * RETENTION_PCT_LOW),
        "Medium-Value": round(avg_ltv["Medium-Value"] * RETENTION_PCT_MID),
        "High-Value": round(avg_ltv["High-Value"] * RETENTION_PCT_HIGH),
    }


def prepare_inference_df(
    records: list[dict[str, Any]] | dict[str, Any] | pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Clean, engineer features, and align inference records to trained feature_columns without Churn."""
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    elif isinstance(records, dict):
        df = pd.DataFrame([records])
    else:
        df = pd.DataFrame(list(records))

    if df.empty:
        return pd.DataFrame(columns=list(feature_columns))

    for col in NUMERIC_COERCE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "DroppedCalls" in df.columns or "BlockedCalls" in df.columns:
        dropped = _get_numeric_col(df, "DroppedCalls")
        blocked = _get_numeric_col(df, "BlockedCalls")
        computed_db = dropped.fillna(0.0) + blocked.fillna(0.0)
        both_missing = dropped.isna() & blocked.isna()
        computed_db = computed_db.where(~both_missing, np.nan)
        if "DroppedBlockedCalls" not in df.columns:
            df["DroppedBlockedCalls"] = computed_db
        else:
            existing_db = pd.to_numeric(df["DroppedBlockedCalls"], errors="coerce")
            df["DroppedBlockedCalls"] = existing_db.where(existing_db.notna(), computed_db)

    df = engineer_features(df)
    aligned = df.reindex(columns=list(feature_columns)).copy()

    for col in aligned.columns:
        if pd.api.types.is_numeric_dtype(aligned[col]) or col in NUMERIC_COERCE_COLUMNS or col in {
            "care_call_rate",
            "drop_block_rate",
            "revenue_per_minute",
            "equipment_age_years",
            "is_new_customer",
            "overage_ratio",
            "has_handset_price",
            "made_retention_call",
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
        }:
            aligned[col] = pd.to_numeric(aligned[col], errors="coerce").astype("float64")
        else:
            s = aligned[col].astype("object")
            aligned[col] = s.where(pd.notna(s), np.nan)

    return aligned


def print_data_summary(df: pd.DataFrame) -> None:
    """Print dataset summary."""
    print(f"Dataset shape: {df.shape}")
    print("\nChurn distribution:")
    print(df["Churn"].value_counts())
    print(f"\nChurn rate: {_churn_to_binary(df['Churn']).mean():.2%}")
    print(f"\nTotal missing cells: {int(df.isnull().sum().sum())}")
