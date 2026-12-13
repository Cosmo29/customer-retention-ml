"""Unit tests for USD per-customer FN/FP cost modeling, ROI, threshold sweep, and Persuadables targeting."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.config import (
    CONTACT_COST_USD,
    CUSTOMER_LTV_MONTHS,
    GROSS_MARGIN,
    LOW_COST_CHECKIN_USD,
    MIN_EXPECTED_ROI,
    OFFER_SUCCESS_RATE,
    PAID_OFFER_LOWER_PROB,
    PERSUADABLE_LOWER_PROB,
    PERSUADABLE_UPPER_PROB,
    PROACTIVE_OFFER_SUCCESS_RATE,
    REACTIVE_CONTACT_COST_USD,
    REACTIVE_OFFER_SUCCESS_RATE,
    RETENTION_PCT_HIGH,
    RETENTION_PCT_MID,
)
from backend.utils.business_metrics import (
    assign_treatment_group,
    calculate_business_impact,
    calculate_customer_roi,
    classify_outreach_tier,
    classify_uplift_quadrant,
    evaluate_persuadables_targeting,
    get_retention_strategy,
    optimize_threshold,
)


def test_calculate_business_impact_exact_per_customer_math_usd():
    # Customer 0: TP (y=1, pred=1), Low-Value, LTV=$200
    # Customer 1: FP (y=0, pred=1), High-Value, LTV=$600
    # Customer 2: FN (y=1, pred=0), Medium-Value, LTV=$400
    # Customer 3: TN (y=0, pred=0), Low-Value, LTV=$250
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 1, 0, 0])
    ltv_usd = np.array([200.0, 600.0, 400.0, 250.0])
    segments = ["Low-Value", "High-Value", "Medium-Value", "Low-Value"]

    impact = calculate_business_impact(
        y_true=y_true,
        y_pred=y_pred,
        ltv_usd=ltv_usd,
        segments=segments,
        contact_cost=2.0,
        success_rate=0.25,
    )

    # TP cost = 2 + 0.03 * 200 = 8; FP cost = 2 + 0.05 * 600 = 32
    expected_investment = 8.0 + 32.0
    expected_gross_saved = 0.25 * 200.0
    expected_baseline_loss = 200.0 + 400.0
    expected_residual_loss = 400.0 + 0.75 * 200.0
    expected_net_profit = expected_gross_saved - expected_investment

    assert impact["true_positives"] == 1
    assert impact["false_positives"] == 1
    assert impact["false_negatives"] == 1
    assert impact["true_negatives"] == 1
    assert impact["baseline_loss_usd"] == pytest.approx(expected_baseline_loss)
    assert impact["total_investment_usd"] == pytest.approx(expected_investment)
    assert impact["gross_saved_value_usd"] == pytest.approx(expected_gross_saved)
    assert impact["residual_churn_loss_usd"] == pytest.approx(expected_residual_loss)
    assert impact["expected_net_profit_usd"] == pytest.approx(expected_net_profit)
    assert impact["roi"] == pytest.approx(expected_net_profit / expected_investment)
    assert (impact["baseline_loss_usd"] - impact["total_cost_with_model_usd"]) == pytest.approx(
        impact["expected_net_profit_usd"]
    )


def test_calculate_business_impact_handles_zero_preds_and_negative_nan_ltv():
    y_true = np.array([1, 0, 1])
    y_pred = np.array([0, 0, 0])
    ltv_usd = np.array([-50.0, np.nan, 300.0])

    impact = calculate_business_impact(y_true=y_true, y_pred=y_pred, ltv_usd=ltv_usd, segments=None)

    assert impact["total_investment_usd"] == 0.0
    assert impact["roi"] == 0.0
    assert impact["expected_net_profit_usd"] == 0.0
    assert impact["baseline_loss_usd"] == pytest.approx(300.0)
    assert impact["total_cost_with_model_usd"] == pytest.approx(300.0)


def test_calculate_business_impact_missing_segments_fallback_to_mid_rate():
    y_true = np.array([1, 1])
    y_pred = np.array([1, 1])
    ltv_usd = np.array([300.0, 300.0])
    segments = [np.nan, None]

    impact = calculate_business_impact(y_true=y_true, y_pred=y_pred, ltv_usd=ltv_usd, segments=segments)
    expected_investment = 2.0 * (CONTACT_COST_USD + RETENTION_PCT_MID * 300.0)
    assert impact["total_investment_usd"] == pytest.approx(expected_investment)


def test_optimize_threshold_selects_profitable_cutoff():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    probs = np.array([0.85, 0.72, 0.65, 0.25, 0.15, 0.10])
    ltv_usd = np.array([400.0] * 6)

    opt = optimize_threshold(y_true=y_true, y_pred_proba=probs, ltv_usd=ltv_usd)

    assert 0.25 < opt["optimal_threshold"] <= 0.65
    assert opt["impact_at_optimal"]["true_positives"] == 3
    assert opt["impact_at_optimal"]["false_positives"] == 0
    assert opt["max_net_profit_usd"] > 0.0
    assert opt["roi_at_optimal"] > 0.0
    assert len(opt["sweep_df"]) == 91


def test_classify_uplift_quadrant_and_persuadables_targeting():
    assert classify_uplift_quadrant(0.20) == "SURE_THING"
    assert classify_uplift_quadrant(PERSUADABLE_LOWER_PROB) == "PERSUADABLE"
    assert classify_uplift_quadrant(0.55) == "PERSUADABLE"
    assert classify_uplift_quadrant(PERSUADABLE_UPPER_PROB) == "PERSUADABLE"
    assert classify_uplift_quadrant(0.80) == "LOST_CAUSE"

    y_true = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 1])
    probs = np.array([0.10, 0.15, 0.35, 0.45, 0.55, 0.70, 0.32, 0.25, 0.85, 0.90])
    # Include a $0 LTV row in band to verify +EV guard skips burning $2 contact cost
    ltv_usd = np.array([300.0, 300.0, 400.0, 400.0, 400.0, 400.0, 0.0, 300.0, 400.0, 400.0])

    df_pers = evaluate_persuadables_targeting(y_true=y_true, y_pred_proba=probs, ltv_usd=ltv_usd)
    assert len(df_pers) == 6
    ev_row = df_pers.loc[df_pers["strategy"] == "Persuadables (+EV in band)"].iloc[0]
    paid_row = df_pers.loc[df_pers["strategy"] == "Paid Tier (0.40-0.75, ROI>=1.0)"].iloc[0]
    two_tier_row = df_pers.loc[df_pers["strategy"] == "Two-Tier Combined (Paid + $0.25 Check-In)"].iloc[0]
    band_row = df_pers.loc[df_pers["strategy"] == "Persuadables (Full band)"].iloc[0]
    blanket_row = df_pers.loc[df_pers["strategy"] == "Blanket Treat-All (100%)"].iloc[0]

    assert ev_row["sure_things_count"] == 3
    assert ev_row["persuadables_count"] == 5
    assert ev_row["lost_causes_count"] == 2
    assert ev_row["customers_targeted"] == 4  # Excludes the $0 LTV customer inside band
    assert paid_row["customers_targeted"] == 3  # 0.45, 0.55, 0.70 with ROI >= 1.0
    assert paid_row["paid_offer_count"] == 3
    assert two_tier_row["paid_offer_count"] == 3
    assert two_tier_row["checkin_count"] == 2
    assert band_row["customers_targeted"] == 5
    assert ev_row["spend_saved_vs_blanket_usd"] > 0.0
    assert blanket_row["profit_vs_blanket_usd"] == pytest.approx(0.0)

    # min_roi filtering narrows Persuadables (+EV in band)
    df_roi = evaluate_persuadables_targeting(y_true=y_true, y_pred_proba=probs, ltv_usd=ltv_usd, min_roi=2.0)
    roi_row = df_roi.loc[df_roi["strategy"] == "Persuadables (+EV in band)"].iloc[0]
    assert roi_row["customers_targeted"] < ev_row["customers_targeted"]


def test_classify_outreach_tier_and_roi_gated_strategy():
    assert classify_outreach_tier(0.25, expected_roi=5.0) == "NO_OFFER"
    assert classify_outreach_tier(0.35, expected_roi=5.0) == "LOW_COST_CHECKIN"
    assert classify_outreach_tier(0.45, expected_roi=0.8, min_roi=1.0) == "LOW_COST_CHECKIN"
    assert classify_outreach_tier(PAID_OFFER_LOWER_PROB, expected_roi=MIN_EXPECTED_ROI) == "PAID_RETENTION_OFFER"
    assert classify_outreach_tier(0.76, expected_roi=5.0) == "ESCALATED_REVIEW"

    # 0.35 risk falls in LOW_COST_CHECKIN ($0.25) even with high LTV
    strat_checkin = get_retention_strategy(monthly_revenue=80.0, churn_prob=0.35, tenure=12, mode="proactive")
    assert strat_checkin["outreach_tier"] == "LOW_COST_CHECKIN"
    assert strat_checkin["checkin_cost_usd"] == pytest.approx(LOW_COST_CHECKIN_USD)
    assert strat_checkin["prob_weighted_net_profit_usd"] > 0.0

    # 0.55 risk with $80/mo (LTV=$480, cost=$21.20) -> prob_weighted_net = 0.55*0.25*480 - 21.2 = 44.8 -> ROI=2.11 >= 1.0
    strat_paid = get_retention_strategy(monthly_revenue=80.0, churn_prob=0.55, tenure=12, mode="proactive")
    assert strat_paid["outreach_tier"] == "PAID_RETENTION_OFFER"
    assert strat_paid["checkin_cost_usd"] == 0.0
    assert strat_paid["prob_weighted_roi"] >= MIN_EXPECTED_ROI


def test_customer_roi_and_mode_aware_retention_strategy_usd():
    monthly_rev = 100.0
    expected_ltv_gross = monthly_rev * CUSTOMER_LTV_MONTHS
    expected_ltv = expected_ltv_gross * GROSS_MARGIN
    expected_cost = CONTACT_COST_USD + RETENTION_PCT_HIGH * expected_ltv

    roi_res = calculate_customer_roi(monthly_revenue=monthly_rev)
    assert roi_res["segment"] == "High-Value"
    assert roi_res["ltv_gross_usd"] == pytest.approx(expected_ltv_gross)
    assert roi_res["ltv_usd"] == pytest.approx(expected_ltv)
    assert roi_res["retention_cost_usd"] == pytest.approx(expected_cost)
    assert roi_res["expected_value_usd"] == pytest.approx(expected_ltv * OFFER_SUCCESS_RATE)
    assert roi_res["worth_retaining"] is True

    strat_pro = get_retention_strategy(monthly_revenue=70.0, churn_prob=0.50, tenure=14, mode="proactive")
    strat_rea = get_retention_strategy(monthly_revenue=70.0, churn_prob=0.50, tenure=14, mode="reactive")
    assert strat_pro["uplift_segment"] == "PERSUADABLE"
    assert strat_pro["contact_cost_used"] == pytest.approx(CONTACT_COST_USD)
    assert strat_pro["success_rate_used"] == pytest.approx(PROACTIVE_OFFER_SUCCESS_RATE)
    assert strat_rea["contact_cost_used"] == pytest.approx(REACTIVE_CONTACT_COST_USD)
    assert strat_rea["success_rate_used"] == pytest.approx(REACTIVE_OFFER_SUCCESS_RATE)

    # Negative MonthlyRevenue should map cleanly to Low-Value and clamp LTV to 0
    strat_neg = get_retention_strategy(monthly_revenue=-6.17, churn_prob=0.80, tenure=10)
    assert strat_neg["segment"] == "Low-Value"
    assert strat_neg["uplift_segment"] == "LOST_CAUSE"
    assert strat_neg["risk_level"] == "HIGH"
    assert strat_neg["ltv_usd"] == 0.0
    assert strat_neg["retention_cost_usd"] == pytest.approx(CONTACT_COST_USD)
    assert strat_neg["worth_retaining"] is False


def test_assign_treatment_group_deterministic_and_persuadables_cap_holdout():
    g1 = assign_treatment_group("CUST_ABC", holdout_rate=0.20)
    g2 = assign_treatment_group("CUST_ABC", holdout_rate=0.20)
    assert g1 == g2
    assert g1 in {"TREATMENT", "CONTROL_NO_OFFER"}
    assert assign_treatment_group("CUST_ABC", holdout_rate=0.0) == "TREATMENT"

    groups = [assign_treatment_group(f"CUST_{i}", holdout_rate=0.25) for i in range(400)]
    control_frac = sum(g == "CONTROL_NO_OFFER" for g in groups) / len(groups)
    assert 0.17 <= control_frac <= 0.33

    # 6 persuadable candidates with varying LTV -> capacity cap=3 should pick highest EV first
    y_true = np.array([1, 1, 1, 1, 1, 1, 0, 0])
    probs = np.array([0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.15, 0.85])
    ltv_usd = np.array([200.0, 250.0, 300.0, 500.0, 700.0, 900.0, 400.0, 400.0])
    cids = [f"C_{i}" for i in range(8)]

    df_cap = evaluate_persuadables_targeting(
        y_true=y_true,
        y_pred_proba=probs,
        ltv_usd=ltv_usd,
        max_targets=3,
        holdout_rate=0.0,
        customer_ids=cids,
    )
    cap_row = df_cap.loc[df_cap["strategy"] == "Persuadables (+EV in band)"].iloc[0]
    assert cap_row["customers_targeted"] == 3
    assert cap_row["control_holdout_count"] == 0
    # Top 3 EV customers have LTV 500, 700, 900 -> mid offer 4%: 3*(2 + 0.04*ltv) = 6 + 84 = 90
    assert cap_row["total_investment_usd"] == pytest.approx(90.0)

    df_ab = evaluate_persuadables_targeting(
        y_true=y_true,
        y_pred_proba=probs,
        ltv_usd=ltv_usd,
        max_targets=None,
        holdout_rate=0.50,
        customer_ids=cids,
    )
    ab_row = df_ab.loc[df_ab["strategy"] == "Persuadables (+EV in band)"].iloc[0]
    assert ab_row["control_holdout_count"] >= 1
    assert ab_row["customers_targeted"] + ab_row["control_holdout_count"] == 6
    assert ab_row["total_investment_usd"] < df_ab.loc[
        df_ab["strategy"] == "Persuadables (Full band)"
    ].iloc[0]["total_investment_usd"]
