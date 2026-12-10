"""Unit tests for per-customer FN/FP cost modeling, ROI, and threshold optimization."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.config import (
    CONTACT_COST_INR,
    CUSTOMER_LTV_MONTHS,
    GROSS_MARGIN,
    OFFER_SUCCESS_RATE,
    USD_TO_INR,
)
from backend.utils.business_metrics import (
    calculate_business_impact,
    calculate_customer_roi,
    get_retention_strategy,
    optimize_threshold,
)


def test_calculate_business_impact_exact_per_customer_math():
    # Customer 0: TP (y=1, pred=1), Low-Value, LTV=10,000
    # Customer 1: FP (y=0, pred=1), High-Value, LTV=20,000
    # Customer 2: FN (y=1, pred=0), Medium-Value, LTV=15,000
    # Customer 3: TN (y=0, pred=0), Low-Value, LTV=12,000
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 1, 0, 0])
    ltv = np.array([10_000.0, 20_000.0, 15_000.0, 12_000.0])
    segments = ["Low-Value", "High-Value", "Medium-Value", "Low-Value"]

    impact = calculate_business_impact(
        y_true=y_true,
        y_pred=y_pred,
        ltv=ltv,
        segments=segments,
        contact_cost=100.0,
        success_rate=0.40,
    )

    # TP cost = 100 + 0.01 * 10000 = 200; FP cost = 100 + 0.02 * 20000 = 500
    expected_investment = 200.0 + 500.0
    expected_gross_saved = 0.40 * 10_000.0
    expected_baseline_loss = 10_000.0 + 15_000.0
    expected_residual_loss = 15_000.0 + 0.60 * 10_000.0
    expected_net_profit = expected_gross_saved - expected_investment

    assert impact["true_positives"] == 1
    assert impact["false_positives"] == 1
    assert impact["false_negatives"] == 1
    assert impact["true_negatives"] == 1
    assert impact["baseline_loss"] == pytest.approx(expected_baseline_loss)
    assert impact["total_investment"] == pytest.approx(expected_investment)
    assert impact["gross_saved_value"] == pytest.approx(expected_gross_saved)
    assert impact["residual_churn_loss"] == pytest.approx(expected_residual_loss)
    assert impact["expected_net_profit"] == pytest.approx(expected_net_profit)
    assert impact["roi"] == pytest.approx(expected_net_profit / expected_investment)
    # Accounting identity: baseline_loss - total_cost_with_model == expected_net_profit
    assert (impact["baseline_loss"] - impact["total_cost_with_model"]) == pytest.approx(
        impact["expected_net_profit"]
    )


def test_calculate_business_impact_handles_zero_preds_and_negative_nan_ltv():
    y_true = np.array([1, 0, 1])
    y_pred = np.array([0, 0, 0])
    ltv = np.array([-500.0, np.nan, 10_000.0])

    impact = calculate_business_impact(y_true=y_true, y_pred=y_pred, ltv=ltv, segments=None)

    assert impact["total_investment"] == 0.0
    assert impact["roi"] == 0.0
    assert impact["expected_net_profit"] == 0.0
    assert impact["baseline_loss"] == pytest.approx(10_000.0)
    assert impact["total_cost_with_model"] == pytest.approx(10_000.0)


def test_calculate_business_impact_missing_segments_fallback_to_mid_rate():
    y_true = np.array([1, 1])
    y_pred = np.array([1, 1])
    ltv = np.array([10_000.0, 10_000.0])
    segments = [np.nan, None]

    impact = calculate_business_impact(y_true=y_true, y_pred=y_pred, ltv=ltv, segments=segments)
    # Fallback is RETENTION_PCT_MID (0.015): 2 * (CONTACT_COST_INR + 0.015 * 10000)
    expected_investment = 2.0 * (CONTACT_COST_INR + 0.015 * 10_000.0)
    assert impact["total_investment"] == pytest.approx(expected_investment)


def test_optimize_threshold_selects_profitable_cutoff():
    # Well-separated probabilities where threshold ~0.4-0.6 captures positives without FPs
    y_true = np.array([1, 1, 1, 0, 0, 0])
    probs = np.array([0.85, 0.72, 0.65, 0.25, 0.15, 0.10])
    ltv = np.array([15_000.0] * 6)

    opt = optimize_threshold(y_true=y_true, y_pred_proba=probs, ltv=ltv)

    assert 0.25 < opt["optimal_threshold"] <= 0.65
    assert opt["impact_at_optimal"]["true_positives"] == 3
    assert opt["impact_at_optimal"]["false_positives"] == 0
    assert opt["max_net_profit"] > 0.0
    assert opt["roi_at_optimal"] > 0.0
    assert len(opt["sweep_df"]) == 91


def test_customer_roi_and_retention_strategy_use_margin_and_contact_cost():
    monthly_rev = 100.0
    expected_ltv_gross = monthly_rev * CUSTOMER_LTV_MONTHS * USD_TO_INR
    expected_ltv = expected_ltv_gross * GROSS_MARGIN
    expected_cost = CONTACT_COST_INR + 0.02 * expected_ltv  # High-Value (>80)

    roi_res = calculate_customer_roi(monthly_revenue=monthly_rev)
    assert roi_res["segment"] == "High-Value"
    assert roi_res["ltv_gross"] == pytest.approx(expected_ltv_gross)
    assert roi_res["ltv"] == pytest.approx(expected_ltv)
    assert roi_res["retention_cost"] == pytest.approx(expected_cost)
    assert roi_res["expected_value"] == pytest.approx(expected_ltv * OFFER_SUCCESS_RATE)
    assert roi_res["worth_retaining"] is True

    # Negative MonthlyRevenue should map cleanly to Low-Value and clamp LTV to 0
    strat_neg = get_retention_strategy(monthly_revenue=-6.17, churn_prob=0.80, tenure=10)
    assert strat_neg["segment"] == "Low-Value"
    assert strat_neg["risk_level"] == "HIGH"
    assert strat_neg["ltv"] == 0.0
    assert strat_neg["retention_cost"] == pytest.approx(CONTACT_COST_INR)
    assert strat_neg["worth_retaining"] is False
