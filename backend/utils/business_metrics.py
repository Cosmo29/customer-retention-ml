"""Business metrics, per-customer FN/FP cost modeling, and ROI threshold optimization."""

from typing import Any

import numpy as np
import pandas as pd

try:
    from backend.config import (
        CONTACT_COST_INR,
        CUSTOMER_LTV_MONTHS,
        DEFAULT_TOPK_FRACTIONS,
        GROSS_MARGIN,
        OFFER_SUCCESS_RATE,
        RETENTION_PCT_HIGH,
        RETENTION_PCT_LOW,
        RETENTION_PCT_MID,
        SEGMENT_BINS,
        SEGMENT_LABELS,
        USD_TO_INR,
    )
except ImportError:  # When backend/ is directly on sys.path
    from config import (
        CONTACT_COST_INR,
        CUSTOMER_LTV_MONTHS,
        DEFAULT_TOPK_FRACTIONS,
        GROSS_MARGIN,
        OFFER_SUCCESS_RATE,
        RETENTION_PCT_HIGH,
        RETENTION_PCT_LOW,
        RETENTION_PCT_MID,
        SEGMENT_BINS,
        SEGMENT_LABELS,
        USD_TO_INR,
    )

SEGMENT_OFFER_PCT = {
    "Low-Value": RETENTION_PCT_LOW,
    "Medium-Value": RETENTION_PCT_MID,
    "High-Value": RETENTION_PCT_HIGH,
}


def _resolve_segment(monthly_revenue: float) -> str:
    """Assign customer value segment using configured MonthlyRevenue bins."""
    if pd.isna(monthly_revenue):
        return SEGMENT_LABELS[1]
    if monthly_revenue > SEGMENT_BINS[2]:
        return SEGMENT_LABELS[2]
    if monthly_revenue > SEGMENT_BINS[1]:
        return SEGMENT_LABELS[1]
    return SEGMENT_LABELS[0]


def _prepare_ltv_and_costs(
    ltv: Any,
    segments: Any = None,
    contact_cost: float = CONTACT_COST_INR,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute non-negative per-customer LTV and intervention cost arrays."""
    ltv_arr = np.maximum(0.0, np.nan_to_num(np.asarray(ltv, dtype=float), nan=0.0))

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
                f"Length mismatch between ltv ({ltv_arr.shape}) and segments ({offer_pct.shape})."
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
    """Core vectorized business impact calculation from pre-validated numpy arrays."""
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

    baseline_loss = float(ltv_arr[actual_pos_mask].sum())
    total_investment = float(intervention_cost[pred_pos_mask].sum())
    gross_saved_value = float((success_rate * ltv_arr[tp_mask]).sum())
    residual_churn_loss = float(
        ltv_arr[fn_mask].sum() + ((1.0 - success_rate) * ltv_arr[tp_mask]).sum()
    )
    total_cost_with_model = total_investment + residual_churn_loss
    expected_net_profit = gross_saved_value - total_investment
    roi = expected_net_profit / total_investment if total_investment > 0 else 0.0

    return {
        "total_customers": int(len(y_t)),
        "actual_churners": int(actual_pos_mask.sum()),
        "predicted_churners": int(pred_pos_mask.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "customers_retained": float(tp * success_rate),
        "baseline_loss": baseline_loss,
        "total_investment": total_investment,
        "gross_saved_value": gross_saved_value,
        "residual_churn_loss": residual_churn_loss,
        "total_cost_with_model": total_cost_with_model,
        "expected_net_profit": expected_net_profit,
        "roi": float(roi),
    }


def calculate_business_impact(
    y_true: Any,
    y_pred: Any,
    ltv: Any,
    segments: Any = None,
    contact_cost: float = CONTACT_COST_INR,
    success_rate: float = OFFER_SUCCESS_RATE,
) -> dict[str, Any]:
    """Calculate per-customer FN/FP cost and Investment-vs-Profit ROI."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred {y_p.shape}.")

    ltv_arr, intervention_cost = _prepare_ltv_and_costs(
        ltv=ltv,
        segments=segments,
        contact_cost=contact_cost,
    )
    if ltv_arr.shape != y_t.shape:
        raise ValueError(f"Shape mismatch: ltv {ltv_arr.shape} vs y_true {y_t.shape}.")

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
    ltv: Any,
    segments: Any = None,
    contact_cost: float = CONTACT_COST_INR,
    success_rate: float = OFFER_SUCCESS_RATE,
    step: float = 0.01,
) -> dict[str, Any]:
    """Sweep probability thresholds [0.05, 0.95] to maximize Expected Net Profit."""
    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_pred_proba, dtype=float)
    if y_t.shape != probs.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred_proba {probs.shape}.")

    ltv_arr, intervention_cost = _prepare_ltv_and_costs(
        ltv=ltv,
        segments=segments,
        contact_cost=contact_cost,
    )
    if ltv_arr.shape != y_t.shape:
        raise ValueError(f"Shape mismatch: ltv {ltv_arr.shape} vs y_true {y_t.shape}.")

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
                "expected_net_profit": impact["expected_net_profit"],
                "roi": impact["roi"],
                "total_investment": impact["total_investment"],
                "gross_saved_value": impact["gross_saved_value"],
                "total_cost_with_model": impact["total_cost_with_model"],
                "predicted_churners": impact["predicted_churners"],
            }
        )

    sweep_df = pd.DataFrame(rows)
    best_idx = int(sweep_df["expected_net_profit"].idxmax())
    best_row = sweep_df.loc[best_idx]
    best_thresh = float(best_row["threshold"])
    best_impact = _compute_impact_from_arrays(
        y_t=y_t,
        y_p=(probs >= best_thresh).astype(int),
        ltv_arr=ltv_arr,
        intervention_cost=intervention_cost,
        success_rate=sr,
    )

    return {
        "optimal_threshold": best_thresh,
        "max_net_profit": float(best_impact["expected_net_profit"]),
        "roi_at_optimal": float(best_impact["roi"]),
        "min_total_cost": float(best_impact["total_cost_with_model"]),
        "impact_at_optimal": best_impact,
        "sweep_df": sweep_df,
        "thresholds": thresholds,
        "net_profits": sweep_df["expected_net_profit"].to_numpy(dtype=float),
        "total_costs": sweep_df["total_cost_with_model"].to_numpy(dtype=float),
    }


def evaluate_topk_targeting(
    y_true: Any,
    y_pred_proba: Any,
    ltv: Any,
    segments: Any = None,
    k_fractions: tuple[float, ...] | list[float] = DEFAULT_TOPK_FRACTIONS,
    contact_cost: float = CONTACT_COST_INR,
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
        ltv=ltv,
        segments=segments,
        contact_cost=contact_cost,
    )
    if ltv_arr.shape != y_t.shape:
        raise ValueError(f"Shape mismatch: ltv {ltv_arr.shape} vs y_true {y_t.shape}.")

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
    treat_all_profit = float(treat_all_impact["expected_net_profit"])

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
        incremental_profit = float(impact["expected_net_profit"]) - random_profit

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
                "total_investment": float(impact["total_investment"]),
                "gross_saved_value": float(impact["gross_saved_value"]),
                "expected_net_profit": float(impact["expected_net_profit"]),
                "roi": float(impact["roi"]),
                "random_baseline_profit": float(random_profit),
                "incremental_profit_vs_random": float(incremental_profit),
            }
        )

    return pd.DataFrame(rows)


def calculate_customer_roi(
    monthly_revenue: float,
    tenure: float | None = None,
    retention_cost: float | None = None,
    segment: str | None = None,
    contact_cost: float = CONTACT_COST_INR,
    success_rate: float = OFFER_SUCCESS_RATE,
) -> dict[str, Any]:
    """Calculate single-customer margin-adjusted LTV, offer cost, and expected ROI."""
    rev = max(0.0, 0.0 if pd.isna(monthly_revenue) else float(monthly_revenue))
    ltv_gross = rev * CUSTOMER_LTV_MONTHS * USD_TO_INR
    ltv = ltv_gross * GROSS_MARGIN

    resolved_segment = segment if segment in SEGMENT_OFFER_PCT else _resolve_segment(rev)
    offer_pct = SEGMENT_OFFER_PCT.get(resolved_segment, RETENTION_PCT_MID)

    if retention_cost is None:
        offer_discount = offer_pct * ltv
        total_cost = float(contact_cost) + offer_discount
    else:
        total_cost = float(retention_cost)

    expected_gross_saved = ltv * float(success_rate)
    expected_net_profit = expected_gross_saved - total_cost
    roi = expected_net_profit / total_cost if total_cost > 0 else 0.0
    worth_retaining = expected_gross_saved > total_cost

    return {
        "segment": resolved_segment,
        "ltv": float(ltv),
        "ltv_gross": float(ltv_gross),
        "retention_cost": float(total_cost),
        "expected_value": float(expected_gross_saved),
        "expected_net_profit": float(expected_net_profit),
        "roi": float(roi),
        "worth_retaining": bool(worth_retaining),
        "tenure_months": None if tenure is None else float(tenure),
    }


def get_retention_strategy(
    monthly_revenue: float,
    churn_prob: float,
    tenure: float | None = None,
    retention_offers: dict[str, float] | None = None,
    threshold: float = 0.20,
    contact_cost: float = CONTACT_COST_INR,
    success_rate: float = OFFER_SUCCESS_RATE,
) -> dict[str, Any]:
    """Get segment-specific retention strategy and expected ROI for a customer."""
    segment = _resolve_segment(monthly_revenue)
    strategies = {
        "High-Value": [
            "Offer 2% LTV retention credit on annual commitment",
            "Assign priority retention specialist",
            "Waive roaming / overage fees for 3 billing cycles",
        ],
        "Medium-Value": [
            "Offer 1.5% LTV plan credit on 12-month renewal",
            "Provide handset upgrade voucher",
            "Enable priority customer care routing",
        ],
        "Low-Value": [
            "Offer 1% LTV bill credit",
            "Proactive network/care check-in",
            "Loyalty bonus minutes package",
        ],
    }

    if churn_prob >= 0.70:
        risk_level = "HIGH"
        urgency = "Immediate action required (48 hours)"
    elif churn_prob >= threshold:
        risk_level = "MEDIUM"
        urgency = "Contact within 1 week"
    else:
        risk_level = "LOW"
        urgency = "Monitor for changes"

    custom_cost = retention_offers.get(segment) if retention_offers is not None else None
    roi_calc = calculate_customer_roi(
        monthly_revenue=monthly_revenue,
        tenure=tenure,
        retention_cost=custom_cost,
        segment=segment,
        contact_cost=contact_cost,
        success_rate=success_rate,
    )

    return {
        "segment": segment,
        "risk_level": risk_level,
        "churn_probability": float(churn_prob),
        "urgency": urgency,
        "retention_cost": roi_calc["retention_cost"],
        "recommended_actions": strategies[segment],
        "ltv": roi_calc["ltv"],
        "ltv_gross": roi_calc["ltv_gross"],
        "expected_net_profit": roi_calc["expected_net_profit"],
        "expected_roi": roi_calc["roi"],
        "worth_retaining": roi_calc["worth_retaining"],
    }


def print_business_impact(impact: dict[str, Any]) -> None:
    """Print formatted business impact summary."""
    print(f"\n{'='*70}")
    print("BUSINESS IMPACT ANALYSIS")
    print(f"{'='*70}")
    print(f"Customer Base:       {impact['total_customers']:,}")
    print(f"Actual Churners:     {impact['actual_churners']:,}")
    print(f"Predicted Churners:  {impact['predicted_churners']:,}")
    print(f"TP / FP / FN / TN:   {impact['true_positives']:,} / {impact['false_positives']:,} / {impact['false_negatives']:,} / {impact['true_negatives']:,}")
    print(f"Baseline Loss:       Rs {impact['baseline_loss']:,.0f}")
    print(f"Total Investment:    Rs {impact['total_investment']:,.0f}")
    print(f"Gross Saved Value:   Rs {impact['gross_saved_value']:,.0f}")
    print(f"Residual Churn Loss: Rs {impact['residual_churn_loss']:,.0f}")
    print(f"Total Cost w/ Model: Rs {impact['total_cost_with_model']:,.0f}")
    print(f"Expected Net Profit: Rs {impact['expected_net_profit']:,.0f}")
    print(f"ROI:                 {impact['roi']:.2%}")
    print(f"{'='*70}\n")
