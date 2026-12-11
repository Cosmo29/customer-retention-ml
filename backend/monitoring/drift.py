"""Data, prediction, and delayed ground-truth drift monitoring against training reference profile (USD)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

try:
    from backend.config import (
        CONTACT_COST_USD,
        PROACTIVE_OFFER_SUCCESS_RATE,
        REACTIVE_CONTACT_COST_USD,
        REACTIVE_OFFER_SUCCESS_RATE,
        SEGMENT_BINS,
        SEGMENT_LABELS,
    )
    from backend.utils.business_metrics import calculate_business_impact
except ImportError:  # When backend/ is directly on sys.path
    from config import (
        CONTACT_COST_USD,
        PROACTIVE_OFFER_SUCCESS_RATE,
        REACTIVE_CONTACT_COST_USD,
        REACTIVE_OFFER_SUCCESS_RATE,
        SEGMENT_BINS,
        SEGMENT_LABELS,
    )
    from utils.business_metrics import calculate_business_impact

PSI_WARN_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.25
EPSILON = 1e-6


def classify_psi_status(psi: float) -> str:
    """Classify PSI value into OK / WARN / ALERT."""
    if psi > PSI_ALERT_THRESHOLD:
        return "ALERT"
    if psi > PSI_WARN_THRESHOLD:
        return "WARN"
    return "OK"


def _worst_status(statuses: list[str]) -> str:
    if "ALERT" in statuses:
        return "ALERT"
    if "WARN" in statuses:
        return "WARN"
    return "OK"


def _resolve_mode_params(mode: str) -> tuple[str, float, float]:
    norm_mode = str(mode).strip().lower()
    if norm_mode == "reactive":
        return "reactive", float(REACTIVE_CONTACT_COST_USD), float(REACTIVE_OFFER_SUCCESS_RATE)
    return "proactive", float(CONTACT_COST_USD), float(PROACTIVE_OFFER_SUCCESS_RATE)


def _compute_psi_from_proportions(ref_props: np.ndarray, curr_props: np.ndarray) -> float:
    """Compute smoothed Population Stability Index between two aligned probability vectors."""
    r = np.asarray(ref_props, dtype=float) + EPSILON
    c = np.asarray(curr_props, dtype=float) + EPSILON
    r = r / r.sum()
    c = c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def _numeric_bin_proportions(values: np.ndarray, bin_edges: list[float]) -> np.ndarray:
    """Bin numeric values safely using training quantile edges widened to [-inf, +inf]."""
    if len(bin_edges) < 2:
        return np.array([1.0], dtype=float)
    extended_edges = np.array([-np.inf, *bin_edges[1:-1], np.inf], dtype=float)
    counts, _ = np.histogram(values, bins=extended_edges)
    total = float(counts.sum())
    return (counts / total).astype(float) if total > 0 else np.zeros(len(extended_edges) - 1, dtype=float)


def _deterministic_reference_sample(bin_edges: list[float], bin_proportions: list[float], size: int = 1000) -> np.ndarray:
    """Reconstruct a deterministic reference sample from stored quantile bin edges & proportions."""
    if len(bin_edges) < 2 or not bin_proportions:
        val = float(bin_edges[0]) if bin_edges else 0.0
        return np.full(size, val, dtype=float)

    props = np.asarray(bin_proportions, dtype=float)
    props = props / max(float(props.sum()), EPSILON)
    counts = np.maximum(1, np.round(props * size).astype(int))
    parts = []
    for idx, count in enumerate(counts):
        lo = float(bin_edges[idx])
        hi = float(bin_edges[idx + 1])
        if lo == hi:
            parts.append(np.full(count, lo, dtype=float))
        else:
            parts.append(np.linspace(lo, hi, count, endpoint=False, dtype=float))
    return np.concatenate(parts)


def _parse_payloads(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Extract normalized payload dictionaries from logged PredictionStore rows."""
    payloads: list[dict[str, Any]] = []
    for rec in records:
        if isinstance(rec.get("payload"), dict):
            payloads.append(rec["payload"])
        elif isinstance(rec.get("payload_json"), str):
            try:
                payloads.append(json.loads(rec["payload_json"]))
            except Exception:
                payloads.append({})
        else:
            payloads.append({})
    return pd.DataFrame(payloads)


def _segment_from_payload(payload_df: pd.DataFrame, n_rows: int) -> pd.Series:
    """Derive customer_segment from payload MonthlyRevenue for delayed USD ROI evaluation."""
    if "MonthlyRevenue" not in payload_df.columns:
        return pd.Series(["Medium-Value"] * n_rows, dtype="object")
    rev = pd.to_numeric(payload_df["MonthlyRevenue"], errors="coerce")
    return pd.cut(rev, bins=SEGMENT_BINS, labels=SEGMENT_LABELS, include_lowest=True).astype("object")


def compute_drift_report(
    records: list[dict[str, Any]],
    reference_profile: dict[str, Any],
    min_samples: int = 20,
    mode: str = "proactive",
) -> dict[str, Any]:
    """Compare mode-filtered inference records against the training baseline for drift & realized USD ROI."""
    norm_mode, contact_cost_usd, success_rate = _resolve_mode_params(mode)
    if any("mode" in rec for rec in records):
        filtered_records = [rec for rec in records if str(rec.get("mode", norm_mode)).strip().lower() == norm_mode]
    else:
        filtered_records = list(records)

    sample_count = len(filtered_records)
    if sample_count < min_samples:
        return {
            "mode": norm_mode,
            "status": "INSUFFICIENT_DATA",
            "overall_status": "INSUFFICIENT_DATA",
            "sample_count": sample_count,
            "min_samples": min_samples,
            "message": (
                f"At least {min_samples} '{norm_mode}' predictions are required for drift detection "
                f"(currently {sample_count})."
            ),
            "prediction_drift": None,
            "numeric_drift": [],
            "categorical_drift": [],
            "delayed_outcomes": None,
        }

    payload_df = _parse_payloads(filtered_records)
    probs = np.asarray([float(r["churn_prob"]) for r in filtered_records], dtype=float)
    flagged_rate = float(np.mean([int(r.get("will_churn", 0)) for r in filtered_records]))

    # 1. Prediction drift
    ref_probs_info = reference_profile.get("train_probs", {})
    prob_edges = ref_probs_info.get("bin_edges", [0.0, 1.0])
    ref_prob_props = np.asarray(ref_probs_info.get("bin_proportions", [1.0]), dtype=float)
    curr_prob_props = _numeric_bin_proportions(probs, prob_edges)
    pred_psi = _compute_psi_from_proportions(ref_prob_props, curr_prob_props)
    pred_status = classify_psi_status(pred_psi)
    ref_mean_prob = float(ref_probs_info.get("mean", 0.0))
    curr_mean_prob = float(np.mean(probs))

    prediction_drift = {
        "psi": pred_psi,
        "status": pred_status,
        "current_mean_prob": curr_mean_prob,
        "reference_mean_prob": ref_mean_prob,
        "mean_prob_shift": curr_mean_prob - ref_mean_prob,
        "flagged_rate": flagged_rate,
        "bin_edges": [float(e) for e in prob_edges],
        "reference_bin_proportions": [float(p) for p in ref_prob_props],
        "current_bin_proportions": [float(p) for p in curr_prob_props],
    }

    # 2. Numeric drift
    numeric_drift: list[dict[str, Any]] = []
    ref_numeric = reference_profile.get("numeric", {})
    for col, ref_stats in ref_numeric.items():
        if col not in payload_df.columns:
            continue
        series = pd.to_numeric(payload_df[col], errors="coerce")
        curr_missing_rate = float(series.isna().mean())
        valid = series.dropna().to_numpy(dtype=float)
        if len(valid) == 0:
            continue

        edges = ref_stats.get("bin_edges", [0.0, 0.0])
        ref_props = np.asarray(ref_stats.get("bin_proportions", [1.0]), dtype=float)
        curr_props = _numeric_bin_proportions(valid, edges)
        psi = _compute_psi_from_proportions(ref_props, curr_props)

        ref_sample = _deterministic_reference_sample(edges, ref_props.tolist(), size=1000)
        ks_res = ks_2samp(valid, ref_sample)

        numeric_drift.append(
            {
                "feature": col,
                "psi": psi,
                "status": classify_psi_status(psi),
                "ks_stat": float(ks_res.statistic),
                "ks_pvalue": float(ks_res.pvalue),
                "current_mean": float(np.mean(valid)),
                "reference_mean": float(ref_stats.get("mean", 0.0)),
                "current_missing_rate": curr_missing_rate,
                "reference_missing_rate": float(ref_stats.get("missing_rate", 0.0)),
            }
        )
    numeric_drift.sort(key=lambda item: item["psi"], reverse=True)

    # 3. Categorical drift
    categorical_drift: list[dict[str, Any]] = []
    ref_categorical = reference_profile.get("categorical", {})
    for col, ref_stats in ref_categorical.items():
        if col not in payload_df.columns:
            continue
        raw_series = payload_df[col]
        curr_missing_rate = float(raw_series.isna().mean())
        cleaned = raw_series.fillna("Missing").astype(str).str.strip().replace("", "Missing")

        if col == "ServiceArea" and "top_areas" in ref_stats:
            top_set = set(ref_stats["top_areas"])
            cleaned = pd.Series(
                np.where(
                    cleaned == "Missing",
                    "Missing",
                    np.where(cleaned.isin(top_set), cleaned, "Other"),
                ),
                index=cleaned.index,
            )

        curr_counts = cleaned.value_counts(normalize=True).to_dict()
        ref_counts = ref_stats.get("proportions", {})
        all_cats = sorted(set(ref_counts.keys()) | set(curr_counts.keys()))
        ref_vec = np.asarray([float(ref_counts.get(cat, 0.0)) for cat in all_cats], dtype=float)
        curr_vec = np.asarray([float(curr_counts.get(cat, 0.0)) for cat in all_cats], dtype=float)

        psi = _compute_psi_from_proportions(ref_vec, curr_vec)
        tvd = float(0.5 * np.sum(np.abs(curr_vec - ref_vec)))

        categorical_drift.append(
            {
                "feature": col,
                "psi": psi,
                "tvd": tvd,
                "status": classify_psi_status(psi),
                "current_missing_rate": curr_missing_rate,
                "reference_missing_rate": float(ref_stats.get("missing_rate", 0.0)),
            }
        )
    categorical_drift.sort(key=lambda item: item["psi"], reverse=True)

    all_statuses = (
        [pred_status]
        + [item["status"] for item in numeric_drift]
        + [item["status"] for item in categorical_drift]
    )
    overall_status = _worst_status(all_statuses)

    # 4. Delayed ground-truth outcomes (mode-aware USD ROI)
    outcome_rows = [
        (idx, rec)
        for idx, rec in enumerate(filtered_records)
        if rec.get("actual_churn") is not None
    ]
    delayed_outcomes: dict[str, Any] | None = None
    if outcome_rows:
        idxs = [i for i, _ in outcome_rows]
        actuals = np.asarray([int(r["actual_churn"]) for _, r in outcome_rows], dtype=int)
        preds = np.asarray([int(r.get("will_churn", 0)) for _, r in outcome_rows], dtype=int)
        out_probs = np.asarray([float(r["churn_prob"]) for _, r in outcome_rows], dtype=float)
        out_ltv = np.asarray([float(r.get("ltv_usd", 0.0)) for _, r in outcome_rows], dtype=float)
        out_exp_roi = np.asarray([float(r.get("expected_roi", 0.0)) for _, r in outcome_rows], dtype=float)

        segments_series = _segment_from_payload(payload_df.iloc[idxs], len(idxs))
        realized_impact = calculate_business_impact(
            y_true=actuals,
            y_pred=preds,
            ltv_usd=out_ltv,
            segments=segments_series,
            contact_cost=contact_cost_usd,
            success_rate=success_rate,
        )

        sent_vals = [r.get("offer_sent") for _, r in outcome_rows if r.get("offer_sent") is not None]
        acc_vals = [
            r.get("offer_accepted")
            for _, r in outcome_rows
            if r.get("offer_sent") == 1 and r.get("offer_accepted") is not None
        ]
        offers_sent_count = int(sum(int(v) for v in sent_vals))
        offers_accepted_count = int(sum(int(v) for v in acc_vals))

        roc_auc_val = (
            float(roc_auc_score(actuals, out_probs))
            if len(np.unique(actuals)) > 1
            else None
        )

        treated_actuals = [
            int(r["actual_churn"])
            for _, r in outcome_rows
            if r.get("treatment_group") == "TREATMENT"
        ]
        control_actuals = [
            int(r["actual_churn"])
            for _, r in outcome_rows
            if r.get("treatment_group") == "CONTROL_NO_OFFER"
        ]
        ab_causal_uplift: dict[str, Any] | None = None
        if treated_actuals and control_actuals:
            treated_ret_rate = float(1.0 - np.mean(treated_actuals))
            control_ret_rate = float(1.0 - np.mean(control_actuals))
            inc_lift = treated_ret_rate - control_ret_rate
            ab_causal_uplift = {
                "treated_count": int(len(treated_actuals)),
                "control_count": int(len(control_actuals)),
                "treated_retention_rate": treated_ret_rate,
                "control_retention_rate": control_ret_rate,
                "incremental_retention_lift": float(inc_lift),
                "incremental_saves": float(inc_lift * len(treated_actuals)),
            }

        delayed_outcomes = {
            "mode": norm_mode,
            "outcomes_count": int(len(actuals)),
            "realized_churn_rate": float(np.mean(actuals)),
            "predicted_flag_rate": float(np.mean(preds)),
            "precision": float(precision_score(actuals, preds, zero_division=0)),
            "recall": float(recall_score(actuals, preds, zero_division=0)),
            "f1": float(f1_score(actuals, preds, zero_division=0)),
            "brier_score": float(brier_score_loss(actuals, out_probs)),
            "roc_auc": roc_auc_val,
            "offers_sent_count": offers_sent_count,
            "offers_accepted_count": offers_accepted_count,
            "realized_acceptance_rate": (
                float(offers_accepted_count / offers_sent_count) if offers_sent_count > 0 else None
            ),
            "avg_expected_roi": float(np.mean(out_exp_roi)),
            "realized_net_profit_usd": float(realized_impact["expected_net_profit_usd"]),
            "realized_roi": float(realized_impact["roi"]),
            "realized_investment_usd": float(realized_impact["total_investment_usd"]),
            "ab_causal_uplift": ab_causal_uplift,
        }

    return {
        "mode": norm_mode,
        "status": overall_status,
        "overall_status": overall_status,
        "sample_count": sample_count,
        "min_samples": min_samples,
        "prediction_drift": prediction_drift,
        "numeric_drift": numeric_drift,
        "categorical_drift": categorical_drift,
        "delayed_outcomes": delayed_outcomes,
    }
