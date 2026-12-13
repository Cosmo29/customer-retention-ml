"""Business metrics, USD unit economics, Top-K & Persuadables-band uplift targeting."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

try:
    from backend.config import (
        CONTACT_COST_USD,
        CUSTOMER_LTV_MONTHS,
        DEFAULT_TOPK_FRACTIONS,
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
        RETENTION_PCT_LOW,
        RETENTION_PCT_MID,
        SEGMENT_BINS,
        SEGMENT_LABELS,
    )
except ImportError:  # When backend/ is directly on sys.path
    from config import (
        CONTACT_COST_USD,
        CUSTOMER_LTV_MONTHS,
        DEFAULT_TOPK_FRACTIONS,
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
        RETENTION_PCT_LOW,
        RETENTION_PCT_MID,
        SEGMENT_BINS,
        SEGMENT_LABELS,
    )

SEGMENT_OFFER_PCT = {
    "Low-Value": RETENTION_PCT_LOW,
    "Medium-Value": RETENTION_PCT_MID,
    "High-Value": RETENTION_PCT_HIGH,
}


def classify_uplift_quadrant(
    churn_prob: float,
    lower_prob: float = PERSUADABLE_LOWER_PROB,
    upper_prob: float = PERSUADABLE_UPPER_PROB,
) -> str:
    """Classify a customer into uplift targeting quadrant by calibrated churn probability."""
    prob = float(churn_prob)
    if prob < lower_prob:
        return "SURE_THING"
    if prob <= upper_prob:
        return "PERSUADABLE"
    return "LOST_CAUSE"


def classify_outreach_tier(
    churn_prob: float,
    expected_roi: float,
    lower_prob: float = PERSUADABLE_LOWER_PROB,
    paid_lower_prob: float = PAID_OFFER_LOWER_PROB,
    upper_prob: float = PERSUADABLE_UPPER_PROB,
    min_roi: float = MIN_EXPECTED_ROI,
) -> str:
    """Assign two-tier ROI-gated retention outreach policy from churn probability and expected ROI."""
    prob = float(churn_prob)
    roi_val = float(expected_roi)
    if prob < lower_prob:
        return "NO_OFFER"
    if prob > upper_prob:
        return "ESCALATED_REVIEW"
    if prob >= paid_lower_prob and roi_val >= float(min_roi):
        return "PAID_RETENTION_OFFER"
    return "LOW_COST_CHECKIN"


def assign_treatment_group(
    customer_id: str | int,
    holdout_rate: float = 0.0,
    salt: str = "cell2cell-ab",
) -> str:
    """Deterministically assign TREATMENT vs CONTROL_NO_OFFER via SHA-256 hash."""
    rate = float(holdout_rate)
    if rate <= 0.0:
        return "TREATMENT"
    if rate >= 1.0:
        return "CONTROL_NO_OFFER"
    digest = hashlib.sha256(f"{salt}:{customer_id}".encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return "CONTROL_NO_OFFER" if fraction < rate else "TREATMENT"


def _resolve_segment(monthly_revenue: float) -> str:
    """Assign customer value segment using configured MonthlyRevenue USD bins."""
    if pd.isna(monthly_revenue):
        return SEGMENT_LABELS[1]
    if monthly_revenue > SEGMENT_BINS[2]:
        return SEGMENT_LABELS[2]
    if monthly_revenue > SEGMENT_BINS[1]:
        return SEGMENT_LABELS[1]
    return SEGMENT_LABELS[0]


def _resolve_mode_economics(
    mode: str = "proactive",
    contact_cost: float | None = None,
    success_rate: float | None = None,
) -> tuple[float, float]:
    """Return (contact_cost_usd, success_rate) for proactive vs reactive mode."""
    is_reactive = str(mode).strip().lower() == "reactive"
    default_cost = REACTIVE_CONTACT_COST_USD if is_reactive else CONTACT_COST_USD
    default_rate = REACTIVE_OFFER_SUCCESS_RATE if is_reactive else PROACTIVE_OFFER_SUCCESS_RATE
    resolved_cost = float(default_cost if contact_cost is None else contact_cost)
    resolved_rate = float(default_rate if success_rate is None else success_rate)
    return resolved_cost, resolved_rate


def _prepare_ltv_and_costs(
    ltv_usd: Any,
    segments: Any = None,
    contact_cost: float = CONTACT_COST_USD,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute non-negative per-customer LTV (USD) and intervention cost (USD) arrays."""
    ltv_arr = np.maximum(0.0, np.nan_to_num(np.asarray(ltv_usd, dtype=float), nan=0.0))

    if segments is None:
        offer_pct = np.full(ltv_arr.shape, RETENTION_PCT_MID, dtype=float)
    else:
        seg_series = pd.Series(segments, dtype="object")
        offer_pct = (
            seg_series.map(SEGMENT_OFFER_PCT)
            .fillna(RETENTION_PCT_MID)
            .to_numpy(dtype=float)
        )
        if offer_pct.shape != ltv_arr.shape:
            raise ValueError(
                f"Length mismatch between ltv_usd ({ltv_arr.shape}) and segments ({offer_pct.shape})."
            )

    offer_discount = offer_pct * ltv_arr
    intervention_cost = float(contact_cost) + offer_discount
    return ltv_arr, intervention_cost


def _compute_impact_from_arrays(
    y_t: np.ndarray,
    y_p: np.ndarray,
    ltv_arr: np.ndarray,
    intervention_cost: np.ndarray,
    success_rate: float,
) -> dict[str, Any]:
    """Core vectorized business impact calculation in USD from pre-validated arrays."""
    tp_mask = (y_t == 1) & (y_p == 1)
    fp_mask = (y_t == 0) & (y_p == 1)
    fn_mask = (y_t == 1) & (y_p == 0)
    tn_mask = (y_t == 0) & (y_p == 0)
    pred_pos_mask = y_p == 1
    actual_pos_mask = y_t == 1

    tp = int(tp_mask.sum())
    fp = int(fp_mask.sum())
    fn = int(fn_mask.sum())
    tn = int(tn_mask.sum())

    baseline_loss_usd = float(ltv_arr[actual_pos_mask].sum())
    total_investment_usd = float(intervention_cost[pred_pos_mask].sum())
    gross_saved_value_usd = float((success_rate * ltv_arr[tp_mask]).sum())
    residual_churn_loss_usd = float(
        ltv_arr[fn_mask].sum() + ((1.0 - success_rate) * ltv_arr[tp_mask]).sum()
    )
    total_cost_with_model_usd = total_investment_usd + residual_churn_loss_usd
    expected_net_profit_usd = gross_saved_value_usd - total_investment_usd
    roi = expected_net_profit_usd / total_investment_usd if total_investment_usd > 0 else 0.0

    return {
        "total_customers": int(len(y_t)),
        "actual_churners": int(actual_pos_mask.sum()),
        "predicted_churners": int(pred_pos_mask.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "customers_retained": float(tp * success_rate),
        "baseline_loss_usd": baseline_loss_usd,
        "total_investment_usd": total_investment_usd,
        "gross_saved_value_usd": gross_saved_value_usd,
        "residual_churn_loss_usd": residual_churn_loss_usd,
        "total_cost_with_model_usd": total_cost_with_model_usd,
        "expected_net_profit_usd": expected_net_profit_usd,
        "roi": float(roi),
    }


def calculate_business_impact(
    y_true: Any,
    y_pred: Any,
    ltv_usd: Any,
    segments: Any = None,
    contact_cost: float = CONTACT_COST_USD,
    success_rate: float = OFFER_SUCCESS_RATE,
) -> dict[str, Any]:
    """Calculate per-customer FN/FP cost and Investment-vs-Profit ROI in USD."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred {y_p.shape}.")

    ltv_arr, intervention_cost = _prepare_ltv_and_costs(
        ltv_usd=ltv_usd,
        segments=segments,
        contact_cost=contact_cost,
    )
    if ltv_arr.shape != y_t.shape:
        raise ValueError(f"Shape mismatch: ltv_usd {ltv_arr.shape} vs y_true {y_t.shape}.")

    return _compute_impact_from_arrays(
        y_t=y_t,
        y_p=y_p,
        ltv_arr=ltv_arr,
        intervention_cost=intervention_cost,
        success_rate=float(success_rate),
    )


def optimize_threshold(
    y_true: Any,
    y_pred_proba: Any,
    ltv_usd: Any,
    segments: Any = None,
    contact_cost: float = CONTACT_COST_USD,
    success_rate: float = OFFER_SUCCESS_RATE,
    step: float = 0.01,
) -> dict[str, Any]:
    """Sweep probability thresholds [0.05, 0.95] to maximize Expected Net Profit (USD)."""
    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_pred_proba, dtype=float)
    if y_t.shape != probs.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred_proba {probs.shape}.")

    ltv_arr, intervention_cost = _prepare_ltv_and_costs(
        ltv_usd=ltv_usd,
        segments=segments,
        contact_cost=contact_cost,
    )
    if ltv_arr.shape != y_t.shape:
        raise ValueError(f"Shape mismatch: ltv_usd {ltv_arr.shape} vs y_true {y_t.shape}.")

    thresholds = np.round(np.arange(0.05, 0.95 + step * 0.5, step), 4)
    rows: list[dict[str, float | int]] = []
    sr = float(success_rate)

    for thresh in thresholds:
        y_p = (probs >= thresh).astype(int)
        impact = _compute_impact_from_arrays(
            y_t=y_t,
            y_p=y_p,
            ltv_arr=ltv_arr,
            intervention_cost=intervention_cost,
            success_rate=sr,
        )
        rows.append(
            {
                "threshold": float(thresh),
                "expected_net_profit_usd": impact["expected_net_profit_usd"],
                "roi": impact["roi"],
                "total_investment_usd": impact["total_investment_usd"],
                "gross_saved_value_usd": impact["gross_saved_value_usd"],
                "total_cost_with_model_usd": impact["total_cost_with_model_usd"],
                "predicted_churners": impact["predicted_churners"],
            }
        )

    sweep_df = pd.DataFrame(rows)
    best_idx = int(sweep_df["expected_net_profit_usd"].idxmax())
    best_thresh = float(sweep_df.loc[best_idx, "threshold"])
    best_impact = _compute_impact_from_arrays(
        y_t=y_t,
        y_p=(probs >= best_thresh).astype(int),
        ltv_arr=ltv_arr,
        intervention_cost=intervention_cost,
        success_rate=sr,
    )

    return {
        "optimal_threshold": best_thresh,
        "max_net_profit_usd": float(best_impact["expected_net_profit_usd"]),
        "roi_at_optimal": float(best_impact["roi"]),
        "min_total_cost_usd": float(best_impact["total_cost_with_model_usd"]),
        "impact_at_optimal": best_impact,
        "sweep_df": sweep_df,
        "thresholds": thresholds,
        "net_profits_usd": sweep_df["expected_net_profit_usd"].to_numpy(dtype=float),
        "total_costs_usd": sweep_df["total_cost_with_model_usd"].to_numpy(dtype=float),
    }


def evaluate_topk_targeting(
    y_true: Any,
    y_pred_proba: Any,
    ltv_usd: Any,
    segments: Any = None,
    k_fractions: tuple[float, ...] | list[float] = DEFAULT_TOPK_FRACTIONS,
    contact_cost: float = CONTACT_COST_USD,
    success_rate: float = OFFER_SUCCESS_RATE,
) -> pd.DataFrame:
    """Evaluate budget-capped Top-K% targeting ranked by churn probability vs random baseline."""
    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_pred_proba, dtype=float)
    if y_t.shape != probs.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred_proba {probs.shape}.")

    n_total = len(y_t)
    if n_total == 0:
        raise ValueError("Cannot evaluate Top-K targeting on an empty dataset.")

    ltv_arr, intervention_cost = _prepare_ltv_and_costs(
        ltv_usd=ltv_usd,
        segments=segments,
        contact_cost=contact_cost,
    )
    if ltv_arr.shape != y_t.shape:
        raise ValueError(f"Shape mismatch: ltv_usd {ltv_arr.shape} vs y_true {y_t.shape}.")

    sr = float(success_rate)
    order = np.argsort(-probs, kind="mergesort")
    total_actual_churners = int(y_t.sum())
    base_churn_rate = total_actual_churners / n_total

    treat_all_impact = _compute_impact_from_arrays(
        y_t=y_t,
        y_p=np.ones(n_total, dtype=int),
        ltv_arr=ltv_arr,
        intervention_cost=intervention_cost,
        success_rate=sr,
    )
    treat_all_profit = float(treat_all_impact["expected_net_profit_usd"])

    rows: list[dict[str, float | int]] = []
    for k in k_fractions:
        if not (0.0 < float(k) <= 1.0):
            raise ValueError(f"k_fraction must be in (0, 1], got {k}.")
        n_target = min(n_total, max(1, int(round(float(k) * n_total))))
        top_idx = order[:n_target]

        y_p = np.zeros(n_total, dtype=int)
        y_p[top_idx] = 1
        impact = _compute_impact_from_arrays(
            y_t=y_t,
            y_p=y_p,
            ltv_arr=ltv_arr,
            intervention_cost=intervention_cost,
            success_rate=sr,
        )

        captured = int(impact["true_positives"])
        recall_k = captured / total_actual_churners if total_actual_churners > 0 else 0.0
        precision_k = captured / n_target
        lift = precision_k / base_churn_rate if base_churn_rate > 0 else 0.0
        random_profit = (n_target / n_total) * treat_all_profit
        incremental_profit = float(impact["expected_net_profit_usd"]) - random_profit

        rows.append(
            {
                "k_fraction": float(k),
                "k_pct": round(float(k) * 100.0, 1),
                "cutoff_probability": float(probs[top_idx[-1]]),
                "customers_targeted": n_target,
                "churners_captured": captured,
                "recall_at_k": float(recall_k),
                "precision_at_k": float(precision_k),
                "lift_vs_random": float(lift),
                "total_investment_usd": float(impact["total_investment_usd"]),
                "gross_saved_value_usd": float(impact["gross_saved_value_usd"]),
                "expected_net_profit_usd": float(impact["expected_net_profit_usd"]),
                "roi": float(impact["roi"]),
                "random_baseline_profit_usd": float(random_profit),
                "incremental_profit_vs_random_usd": float(incremental_profit),
            }
        )

    return pd.DataFrame(rows)


def evaluate_persuadables_targeting(
    y_true: Any,
    y_pred_proba: Any,
    ltv_usd: Any,
    segments: Any = None,
    contact_cost: float = CONTACT_COST_USD,
    success_rate: float = PROACTIVE_OFFER_SUCCESS_RATE,
    lower_prob: float = PERSUADABLE_LOWER_PROB,
    upper_prob: float = PERSUADABLE_UPPER_PROB,
    max_targets: int | None = None,
    holdout_rate: float = 0.0,
    customer_ids: Any = None,
    min_roi: float = 0.0,
    paid_lower_prob: float = PAID_OFFER_LOWER_PROB,
    checkin_cost: float = LOW_COST_CHECKIN_USD,
) -> pd.DataFrame:
    """Compare Persuadables-band, Paid-Tier (ROI-gated), Two-Tier, Top-30%, and Blanket strategies."""
    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_pred_proba, dtype=float)
    if y_t.shape != probs.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred_proba {probs.shape}.")

    n_total = len(y_t)
    if n_total == 0:
        raise ValueError("Cannot evaluate Persuadables targeting on an empty dataset.")

    ltv_arr, intervention_cost = _prepare_ltv_and_costs(
        ltv_usd=ltv_usd,
        segments=segments,
        contact_cost=contact_cost,
    )
    if ltv_arr.shape != y_t.shape:
        raise ValueError(f"Shape mismatch: ltv_usd {ltv_arr.shape} vs y_true {y_t.shape}.")

    sr = float(success_rate)
    total_actual_churners = int(y_t.sum())
    base_churn_rate = total_actual_churners / n_total

    sure_thing_mask = probs < lower_prob
    persuadable_band_mask = (probs >= lower_prob) & (probs <= upper_prob)
    lost_cause_mask = probs > upper_prob
    expected_customer_net = (probs * sr * ltv_arr) - intervention_cost
    prob_weighted_roi = np.where(intervention_cost > 0.0, expected_customer_net / intervention_cost, 0.0)
    eligible_ev_mask = persuadable_band_mask & (expected_customer_net > 0.0)
    if float(min_roi) > 0.0:
        eligible_ev_mask = eligible_ev_mask & (prob_weighted_roi >= float(min_roi))

    paid_min_roi = max(float(min_roi), MIN_EXPECTED_ROI)
    paid_tier_mask = (
        (probs >= paid_lower_prob)
        & (probs <= upper_prob)
        & (expected_customer_net > 0.0)
        & (prob_weighted_roi >= paid_min_roi)
    )
    checkin_tier_mask = persuadable_band_mask & (~paid_tier_mask)

    # Rank eligible +EV persuadables by expected_customer_net descending and apply capacity cap if given
    selected_ev_mask = eligible_ev_mask.copy()
    if max_targets is not None and int(max_targets) > 0:
        eligible_indices = np.flatnonzero(eligible_ev_mask)
        if len(eligible_indices) > int(max_targets):
            ev_order = eligible_indices[np.argsort(-expected_customer_net[eligible_indices], kind="mergesort")]
            selected_ev_mask = np.zeros(n_total, dtype=bool)
            selected_ev_mask[ev_order[: int(max_targets)]] = True

    # Apply deterministic A/B holdout control split on selected persuadables ($0 spend for controls)
    control_mask = np.zeros(n_total, dtype=bool)
    if float(holdout_rate) > 0.0:
        ids_seq = list(range(n_total)) if customer_ids is None else list(customer_ids)
        if len(ids_seq) != n_total:
            raise ValueError(f"Length mismatch: customer_ids ({len(ids_seq)}) vs y_true ({n_total}).")
        for idx in np.flatnonzero(selected_ev_mask):
            if assign_treatment_group(ids_seq[idx], holdout_rate=float(holdout_rate)) == "CONTROL_NO_OFFER":
                control_mask[idx] = True

    persuadable_ev_treated_mask = selected_ev_mask & (~control_mask)
    control_holdout_count = int(control_mask.sum())

    top30_n = min(n_total, max(1, int(round(0.30 * n_total))))
    order = np.argsort(-probs, kind="mergesort")
    top30_mask = np.zeros(n_total, dtype=bool)
    top30_mask[order[:top30_n]] = True

    blanket_mask = np.ones(n_total, dtype=bool)
    blanket_impact = _compute_impact_from_arrays(
        y_t=y_t,
        y_p=blanket_mask.astype(int),
        ltv_arr=ltv_arr,
        intervention_cost=intervention_cost,
        success_rate=sr,
    )
    blanket_profit = float(blanket_impact["expected_net_profit_usd"])
    blanket_spend = float(blanket_impact["total_investment_usd"])

    # Conservative 5% save rate for automated $0.25 check-ins vs full save rate for paid retention offers
    checkin_sr = min(sr, 0.05)
    two_tier_mask = paid_tier_mask | checkin_tier_mask
    two_tier_costs = np.where(paid_tier_mask, intervention_cost, float(checkin_cost))
    two_tier_rates = np.where(paid_tier_mask, sr, checkin_sr)

    strategy_configs = [
        ("Persuadables (+EV in band)", persuadable_ev_treated_mask, control_holdout_count, int(persuadable_ev_treated_mask.sum()), 0, intervention_cost, None),
        ("Paid Tier (0.40-0.75, ROI>=1.0)", paid_tier_mask, 0, int(paid_tier_mask.sum()), 0, intervention_cost, None),
        ("Two-Tier Combined (Paid + $0.25 Check-In)", two_tier_mask, 0, int(paid_tier_mask.sum()), int(checkin_tier_mask.sum()), two_tier_costs, two_tier_rates),
        ("Persuadables (Full band)", persuadable_band_mask, 0, int(persuadable_band_mask.sum()), 0, intervention_cost, None),
        ("Top-30% (Ranked)", top30_mask, 0, int(top30_mask.sum()), 0, intervention_cost, None),
        ("Blanket Treat-All (100%)", blanket_mask, 0, int(blanket_mask.sum()), 0, intervention_cost, None),
    ]

    sure_count = int(sure_thing_mask.sum())
    pers_count = int(persuadable_band_mask.sum())
    lost_count = int(lost_cause_mask.sum())

    rows: list[dict[str, Any]] = []
    for name, mask, holdout_cnt, paid_cnt, checkin_cnt, cost_arr, rate_arr in strategy_configs:
        y_p = mask.astype(int)
        if rate_arr is None:
            impact = _compute_impact_from_arrays(
                y_t=y_t,
                y_p=y_p,
                ltv_arr=ltv_arr,
                intervention_cost=cost_arr,
                success_rate=sr,
            )
            gross_saved = float(impact["gross_saved_value_usd"])
            spend = float(impact["total_investment_usd"])
            net_profit = float(impact["expected_net_profit_usd"])
            roi_val = float(impact["roi"])
            captured = int(impact["true_positives"])
        else:
            tp_mask = (y_t == 1) & mask
            spend = float(cost_arr[mask].sum())
            gross_saved = float((rate_arr[tp_mask] * ltv_arr[tp_mask]).sum())
            net_profit = gross_saved - spend
            roi_val = net_profit / spend if spend > 0.0 else 0.0
            captured = int(tp_mask.sum())

        n_targeted = int(mask.sum())
        recall_val = captured / total_actual_churners if total_actual_churners > 0 else 0.0
        precision_val = captured / n_targeted if n_targeted > 0 else 0.0
        lift_val = precision_val / base_churn_rate if (base_churn_rate > 0 and n_targeted > 0) else 0.0

        rows.append(
            {
                "strategy": name,
                "customers_targeted": n_targeted,
                "paid_offer_count": paid_cnt,
                "checkin_count": checkin_cnt,
                "control_holdout_count": int(holdout_cnt),
                "target_share": float(n_targeted / n_total),
                "churners_captured": captured,
                "recall": float(recall_val),
                "precision": float(precision_val),
                "lift_vs_random": float(lift_val),
                "total_investment_usd": spend,
                "gross_saved_value_usd": gross_saved,
                "expected_net_profit_usd": net_profit,
                "roi": float(roi_val),
                "profit_vs_blanket_usd": float(net_profit - blanket_profit),
                "spend_saved_vs_blanket_usd": float(blanket_spend - spend),
                "sure_things_count": sure_count,
                "persuadables_count": pers_count,
                "lost_causes_count": lost_count,
            }
        )

    return pd.DataFrame(rows)


def calculate_customer_roi(
    monthly_revenue: float,
    tenure: float | None = None,
    retention_cost_usd: float | None = None,
    segment: str | None = None,
    contact_cost: float = CONTACT_COST_USD,
    success_rate: float = OFFER_SUCCESS_RATE,
) -> dict[str, Any]:
    """Calculate single-customer margin-adjusted LTV, offer cost, and expected ROI in USD."""
    rev = max(0.0, 0.0 if pd.isna(monthly_revenue) else float(monthly_revenue))
    ltv_gross_usd = rev * CUSTOMER_LTV_MONTHS
    ltv_usd = ltv_gross_usd * GROSS_MARGIN

    resolved_segment = segment if segment in SEGMENT_OFFER_PCT else _resolve_segment(rev)
    offer_pct = SEGMENT_OFFER_PCT.get(resolved_segment, RETENTION_PCT_MID)

    if retention_cost_usd is None:
        offer_discount = offer_pct * ltv_usd
        total_cost_usd = float(contact_cost) + offer_discount
    else:
        total_cost_usd = float(retention_cost_usd)

    expected_gross_saved = ltv_usd * float(success_rate)
    expected_net_profit = expected_gross_saved - total_cost_usd
    roi = expected_net_profit / total_cost_usd if total_cost_usd > 0 else 0.0
    worth_retaining = expected_gross_saved > total_cost_usd

    return {
        "segment": resolved_segment,
        "ltv_usd": float(ltv_usd),
        "ltv_gross_usd": float(ltv_gross_usd),
        "retention_cost_usd": float(total_cost_usd),
        "expected_value_usd": float(expected_gross_saved),
        "expected_net_profit_usd": float(expected_net_profit),
        "roi": float(roi),
        "worth_retaining": bool(worth_retaining),
        "tenure_months": None if tenure is None else float(tenure),
    }


def get_retention_strategy(
    monthly_revenue: float,
    churn_prob: float,
    tenure: float | None = None,
    mode: str = "proactive",
    retention_offers: dict[str, float] | None = None,
    threshold: float = 0.30,
    contact_cost: float | None = None,
    success_rate: float | None = None,
    lower_prob: float = PERSUADABLE_LOWER_PROB,
    upper_prob: float = PERSUADABLE_UPPER_PROB,
    min_roi: float = MIN_EXPECTED_ROI,
) -> dict[str, Any]:
    """Get mode-aware, segment-, uplift-quadrant-, and ROI-tier-specific retention strategy in USD."""
    resolved_cost, resolved_rate = _resolve_mode_economics(
        mode=mode,
        contact_cost=contact_cost,
        success_rate=success_rate,
    )
    segment = _resolve_segment(monthly_revenue)
    uplift_segment = classify_uplift_quadrant(
        churn_prob=churn_prob,
        lower_prob=lower_prob,
        upper_prob=upper_prob,
    )

    custom_cost = retention_offers.get(segment) if retention_offers is not None else None
    roi_calc = calculate_customer_roi(
        monthly_revenue=monthly_revenue,
        tenure=tenure,
        retention_cost_usd=custom_cost,
        segment=segment,
        contact_cost=resolved_cost,
        success_rate=resolved_rate,
    )

    prob_weighted_net = (float(churn_prob) * resolved_rate * roi_calc["ltv_usd"]) - roi_calc["retention_cost_usd"]
    prob_weighted_roi = (
        prob_weighted_net / roi_calc["retention_cost_usd"] if roi_calc["retention_cost_usd"] > 0 else 0.0
    )
    outreach_tier = classify_outreach_tier(
        churn_prob=churn_prob,
        expected_roi=prob_weighted_roi,
        lower_prob=lower_prob,
        upper_prob=upper_prob,
        min_roi=min_roi,
    )
    checkin_cost_usd = float(LOW_COST_CHECKIN_USD) if outreach_tier == "LOW_COST_CHECKIN" else 0.0

    if outreach_tier == "ESCALATED_REVIEW":
        actions = [
            "Do not burn promotional credit; route to root-cause / exit feedback survey",
            "Schedule senior save-desk review only if strategic account",
            "Inspect handset age and network drop drivers before offering subsidy",
        ]
    elif outreach_tier == "NO_OFFER":
        actions = [
            "No discount required; keep in low-cost automated lifecycle nurture",
            "Monitor service quality metrics for sudden drop/care spikes",
        ]
    elif outreach_tier == "LOW_COST_CHECKIN":
        actions = [
            "Send low-cost automated SMS/in-app service quality check-in ($0.25, no promo credit)",
            "Offer self-service plan/usage check without paid discount",
            "Escalate to paid retention offer only if churn risk crosses 40% with ROI >= 1.0x",
        ]
    else:
        segment_actions = {
            "High-Value": [
                "Offer 5% LTV retention credit on 12-month renewal",
                "Assign dedicated retention specialist outreach",
                "Waive roaming or overage fees for next 2 billing cycles",
            ],
            "Medium-Value": [
                "Offer 4% LTV plan credit on annual commitment",
                "Provide eligible handset upgrade voucher",
                "Enable priority customer care routing",
            ],
            "Low-Value": [
                "Offer 3% LTV bill credit via automated SMS/app campaign",
                "Trigger proactive care & network quality check-in",
                "Offer bonus minutes / data add-on pack",
            ],
        }
        actions = segment_actions[segment]

    if outreach_tier == "ESCALATED_REVIEW":
        risk_level = "HIGH"
        urgency = "Immediate escalated review (Lost-Cause guard)"
    elif outreach_tier == "PAID_RETENTION_OFFER":
        risk_level = "MEDIUM"
        urgency = "Target now (Paid retention offer — ROI >= threshold)"
    elif outreach_tier == "LOW_COST_CHECKIN":
        risk_level = "MEDIUM"
        urgency = "Low-cost automated check-in ($0.25 — preserve promo budget)"
    else:
        risk_level = "LOW"
        urgency = "Monitor only (Sure-Thing — save promo budget)"

    return {
        "segment": segment,
        "uplift_segment": uplift_segment,
        "outreach_tier": outreach_tier,
        "mode": str(mode).strip().lower(),
        "risk_level": risk_level,
        "churn_probability": float(churn_prob),
        "urgency": urgency,
        "ltv_usd": roi_calc["ltv_usd"],
        "ltv_gross_usd": roi_calc["ltv_gross_usd"],
        "retention_cost_usd": roi_calc["retention_cost_usd"],
        "checkin_cost_usd": checkin_cost_usd,
        "expected_net_profit_usd": roi_calc["expected_net_profit_usd"],
        "expected_roi": roi_calc["roi"],
        "prob_weighted_net_profit_usd": float(prob_weighted_net),
        "prob_weighted_roi": float(prob_weighted_roi),
        "worth_retaining": roi_calc["worth_retaining"],
        "recommended_actions": actions,
        "contact_cost_used": resolved_cost,
        "success_rate_used": resolved_rate,
    }


def print_business_impact(impact: dict[str, Any]) -> None:
    """Print formatted USD business impact summary."""
    print(f"\n{'='*70}")
    print("BUSINESS IMPACT ANALYSIS (USD)")
    print(f"{'='*70}")
    print(f"Customer Base:       {impact['total_customers']:,}")
    print(f"Actual Churners:     {impact['actual_churners']:,}")
    print(f"Predicted Churners:  {impact['predicted_churners']:,}")
    print(
        f"TP / FP / FN / TN:   {impact['true_positives']:,} / {impact['false_positives']:,} / "
        f"{impact['false_negatives']:,} / {impact['true_negatives']:,}"
    )
    print(f"Baseline Loss:       ${impact['baseline_loss_usd']:,.2f}")
    print(f"Total Investment:    ${impact['total_investment_usd']:,.2f}")
    print(f"Gross Saved Value:   ${impact['gross_saved_value_usd']:,.2f}")
    print(f"Residual Churn Loss: ${impact['residual_churn_loss_usd']:,.2f}")
    print(f"Total Cost w/ Model: ${impact['total_cost_with_model_usd']:,.2f}")
    print(f"Expected Net Profit: ${impact['expected_net_profit_usd']:,.2f}")
    print(f"ROI:                 {impact['roi']:.2%}")
    print(f"{'='*70}\n")
