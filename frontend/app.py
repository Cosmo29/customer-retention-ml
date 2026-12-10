"""3-Tab Streamlit dashboard for Cell2Cell churn prediction, Top-K targeting, and drift monitoring.

Run with: .venv\\Scripts\\streamlit.exe run frontend/app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import (
    CONTACT_COST_INR,
    CUSTOMER_LTV_MONTHS,
    DATA_PATH,
    GROSS_MARGIN,
    OFFER_SUCCESS_RATE,
    RANDOM_STATE,
    RECOMMENDED_TOPK,
    USD_TO_INR,
)
from backend.core.data_loader import prepare_inference_df
from backend.models.classifier import explain_single_prediction
from backend.monitoring.drift import compute_drift_report
from backend.utils.business_metrics import calculate_customer_roi, get_retention_strategy
from backend.utils.store import PredictionStore

ARTIFACT_PATH = ROOT_DIR / "artifacts" / "churn_model.joblib"
MODEL_VERSION = "cell2cell-xgb-v1"


@st.cache_resource
def load_model_bundle() -> dict[str, Any] | None:
    """Load the frozen Cell2Cell model bundle from disk."""
    if ARTIFACT_PATH.exists():
        return joblib.load(ARTIFACT_PATH)
    return None


@st.cache_resource
def get_prediction_store() -> PredictionStore:
    """Return shared SQLite PredictionStore instance."""
    return PredictionStore()


def resolve_recommended_cutoff(bundle: dict[str, Any]) -> float:
    """Resolve Top-30% probability cutoff from bundle summary."""
    rec_k = float(bundle.get("recommended_topk", RECOMMENDED_TOPK))
    for row in bundle.get("topk_test_summary", []):
        if abs(float(row.get("k_fraction", -1.0)) - rec_k) < 1e-6:
            return float(row["cutoff_probability"])
    return float(bundle.get("optimal_threshold", 0.35))


def build_shap_figure(drivers: list[dict[str, Any]]) -> go.Figure:
    """Create Plotly horizontal bar chart for local Top-N SHAP drivers."""
    ordered = list(reversed(drivers))
    features = [item["feature"] for item in ordered]
    values = [item["shap_value"] for item in ordered]
    colors = ["#ef4444" if v > 0 else "#2563eb" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Top Local SHAP Drivers (+ increases churn, - decreases churn)",
        xaxis_title="SHAP Value (Log-Odds Contribution)",
        yaxis_title="",
        height=320,
        margin=dict(l=20, r=40, t=45, b=35),
    )
    return fig


def build_score_shift_figure(pred_drift: dict[str, Any]) -> go.Figure:
    """Create Plotly grouped bar chart comparing training OOF vs live score distributions."""
    edges = pred_drift["bin_edges"]
    labels = [f"{edges[i]:.2f}-{edges[i + 1]:.2f}" for i in range(len(edges) - 1)]
    ref_pct = [p * 100.0 for p in pred_drift["reference_bin_proportions"]]
    curr_pct = [p * 100.0 for p in pred_drift["current_bin_proportions"]]

    fig = go.Figure(
        data=[
            go.Bar(name="Reference (Train OOF)", x=labels, y=ref_pct, marker_color="#64748b"),
            go.Bar(name="Recent Live Predictions", x=labels, y=curr_pct, marker_color="#2563eb"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Predicted Churn Probability Distribution Shift",
        xaxis_title="Probability Quantile Bin",
        yaxis_title="Share of Customers (%)",
        height=340,
        margin=dict(l=20, r=20, t=45, b=40),
    )
    return fig


def render_dashboard() -> None:
    """Render the 3-tab Cell2Cell Retention & Monitoring Streamlit UI."""
    st.set_page_config(page_title="Cell2Cell Retention & Drift Platform", layout="wide")

    st.title("Cell2Cell Customer Retention & Drift Platform")
    st.caption("Calibrated XGBoost churn risk scoring, Top-K budget-capped ROI targeting, SHAP explainability, and live drift monitoring")

    bundle = load_model_bundle()
    if not bundle:
        st.error("No trained model found at `artifacts/churn_model.joblib`. Run `scripts/train.py` first.")
        st.stop()

    store = get_prediction_store()
    recommended_cutoff = resolve_recommended_cutoff(bundle)
    test_metrics = bundle["test_metrics"]
    topk_30 = next(
        (r for r in bundle.get("topk_test_summary", []) if abs(float(r.get("k_fraction", 0)) - 0.30) < 1e-6),
        None,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Model & Calibration", f"XGBoost ({bundle['calibration_method']})")
    k2.metric("Holdout ROC-AUC", f"{test_metrics['roc_auc']:.4f}")
    k3.metric("Holdout Brier Score", f"{test_metrics['brier_score']:.4f}")
    if topk_30:
        k4.metric("Top-30% Lift vs Random", f"{topk_30['lift_vs_random']:.2f}x", delta=f"Cutoff: {recommended_cutoff:.3f}")
        k5.metric("Top-30% Holdout ROI", f"{topk_30['roi']:.2f}x", delta=f"Net: Rs {topk_30['expected_net_profit']/1e6:.2f}M")

    tab1, tab2, tab3 = st.tabs(
        [
            "Single Prediction & SHAP Drivers",
            "Batch Scoring & Top-K Targeting",
            "Model Monitoring & Drift",
        ]
    )

    # ---------------- TAB 1: SINGLE PREDICTION & SHAP ----------------
    with tab1:
        st.subheader("Customer Profile Input")
        with st.form("single_prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                customer_id = st.text_input("Customer ID", value="C2C_DEMO_001")
                monthly_revenue = st.number_input("Monthly Revenue (USD)", min_value=-20.0, max_value=2000.0, value=62.50, step=2.5)
                st.caption(
                    f"INR Preview: Rs {monthly_revenue * USD_TO_INR:,.0f}/mo | "
                    f"Margin-Adjusted 12m LTV: Rs {max(0.0, monthly_revenue) * CUSTOMER_LTV_MONTHS * USD_TO_INR * GROSS_MARGIN:,.0f}"
                )
                total_recurring = st.number_input("Total Recurring Charge (USD)", min_value=-20.0, max_value=1000.0, value=55.0, step=2.5)
                monthly_minutes = st.number_input("Monthly Minutes", min_value=0.0, max_value=10000.0, value=380.0, step=20.0)
                perc_change_min = st.number_input("% Change in Minutes", min_value=-5000.0, max_value=5000.0, value=-45.0, step=10.0)

            with c2:
                months_in_service = st.number_input("Months in Service", min_value=1, max_value=120, value=16, step=1)
                current_equip_days = st.number_input("Current Equipment Age (Days)", min_value=0, max_value=3000, value=480, step=15)
                care_calls = st.number_input("Customer Care Calls", min_value=0.0, max_value=400.0, value=2.5, step=0.5)
                dropped_calls = st.number_input("Dropped Calls", min_value=0.0, max_value=300.0, value=3.0, step=0.5)
                blocked_calls = st.number_input("Blocked Calls", min_value=0.0, max_value=400.0, value=1.0, step=0.5)

            with c3:
                handset_price = st.selectbox(
                    "Handset Price (USD)",
                    ["Unknown", "10", "30", "60", "80", "100", "130", "150", "200", "250", "300", "400"],
                    index=0,
                )
                top_areas = bundle["reference_profile"]["categorical"]["ServiceArea"].get("top_areas", [])
                service_area_choice = st.selectbox("Service Area", ["(Missing)", *top_areas, "OTHER_UNSEEN"])
                unique_subs = st.number_input("Unique Subscribers on Account", min_value=1, max_value=20, value=1, step=1)
                age_hh1 = st.number_input("Primary Household Age (0 = Missing)", min_value=0, max_value=100, value=38, step=1)
                credit_rating = st.selectbox(
                    "Credit Rating",
                    ["1-Highest", "2-High", "3-Good", "4-Medium", "5-Low", "6-VeryLow", "7-Lowest"],
                    index=2,
                )

            submitted = st.form_submit_button("Predict Churn & Explain Drivers", type="primary", use_container_width=True)

        if submitted:
            payload = {
                "CustomerID": customer_id,
                "MonthlyRevenue": float(monthly_revenue),
                "TotalRecurringCharge": float(total_recurring),
                "MonthlyMinutes": float(monthly_minutes),
                "PercChangeMinutes": float(perc_change_min),
                "MonthsInService": float(months_in_service),
                "CurrentEquipmentDays": float(current_equip_days),
                "CustomerCareCalls": float(care_calls),
                "DroppedCalls": float(dropped_calls),
                "BlockedCalls": float(blocked_calls),
                "DroppedBlockedCalls": float(dropped_calls + blocked_calls),
                "HandsetPrice": handset_price,
                "ServiceArea": None if service_area_choice == "(Missing)" else service_area_choice,
                "UniqueSubs": int(unique_subs),
                "AgeHH1": np.nan if age_hh1 == 0 else float(age_hh1),
                "CreditRating": credit_rating,
            }
            t0 = time.perf_counter()
            X_inf = prepare_inference_df([payload], bundle["feature_columns"])
            X_proc = bundle["preprocessor"].transform(X_inf)
            churn_prob = float(bundle["model"].predict_proba(X_proc)[0, 1])
            drivers = explain_single_prediction(bundle, X_inf, top_n=5)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            will_churn = bool(churn_prob >= recommended_cutoff)
            strategy = get_retention_strategy(
                monthly_revenue=float(monthly_revenue),
                churn_prob=churn_prob,
                tenure=float(months_in_service),
                threshold=recommended_cutoff,
                contact_cost=CONTACT_COST_INR,
                success_rate=OFFER_SUCCESS_RATE,
            )

            logged_payload = {**payload, **X_inf.iloc[0].to_dict()}
            pred_id = store.log_prediction(
                customer_id=customer_id,
                payload=logged_payload,
                churn_prob=churn_prob,
                will_churn=will_churn,
                risk_level=strategy["risk_level"],
                recommended_cutoff=recommended_cutoff,
                ltv_inr=strategy["ltv"],
                intervention_cost_inr=strategy["retention_cost"],
                expected_roi=strategy["expected_roi"],
                latency_ms=latency_ms,
                model_version=MODEL_VERSION,
            )
            st.session_state["last_prediction"] = {
                "prediction_id": pred_id,
                "customer_id": customer_id,
                "churn_prob": churn_prob,
                "will_churn": will_churn,
                "strategy": strategy,
                "drivers": drivers,
                "latency_ms": latency_ms,
            }

        last_pred = st.session_state.get("last_prediction")
        if last_pred:
            strategy = last_pred["strategy"]
            st.divider()
            r1, r2, r3, r4, r5 = st.columns(5)
            r1.metric("Churn Probability", f"{last_pred['churn_prob']:.1%}", delta=f"Top-30% Cutoff: {recommended_cutoff:.1%}")
            r2.metric("Risk Tier & Target", strategy["risk_level"], delta="FLAGGED (Top-30%)" if last_pred["will_churn"] else "Below Cutoff")
            r3.metric("Annual Margin LTV", f"Rs {strategy['ltv']:,.0f}", delta=strategy["segment"])
            r4.metric("Intervention Cost", f"Rs {strategy['retention_cost']:,.0f}", delta=f"Contact Rs {CONTACT_COST_INR:.0f} + Offer")
            r5.metric("Expected Net Profit", f"Rs {strategy['expected_net_profit']:,.0f}", delta=f"ROI: {strategy['expected_roi']:.2f}x")

            left, right = st.columns([1.3, 1.0])
            with left:
                st.plotly_chart(build_shap_figure(last_pred["drivers"]), use_container_width=True)
            with right:
                st.markdown(f"**Urgency:** `{strategy['urgency']}`")
                st.markdown(f"**Logged Prediction ID:** `{last_pred['prediction_id']}` ({last_pred['latency_ms']:.1f} ms)")
                st.markdown("**Recommended Retention Actions:**")
                for act in strategy["recommended_actions"]:
                    st.markdown(f"- {act}")

            with st.expander("Record Delayed Ground-Truth Outcome (for Tab 3 Demo)", expanded=False):
                with st.form("record_outcome_form"):
                    oc1, oc2, oc3 = st.columns(3)
                    actual_churn = oc1.selectbox("Actual Churn Outcome", [0, 1], format_func=lambda x: "1 - Churned" if x == 1 else "0 - Retained")
                    offer_sent = oc2.checkbox("Retention Offer Sent?", value=last_pred["will_churn"])
                    offer_accepted = oc3.checkbox("Offer Accepted?", value=False)
                    if st.form_submit_button("Save Outcome to SQLite"):
                        updated = store.record_outcome(
                            prediction_id=last_pred["prediction_id"],
                            actual_churn=actual_churn,
                            offer_sent=offer_sent,
                            offer_accepted=offer_accepted,
                        )
                        if updated:
                            st.success(f"Recorded delayed outcome for Prediction ID {last_pred['prediction_id']}.")

    # ---------------- TAB 2: BATCH SCORING & TOP-K TARGETING ----------------
    with tab2:
        st.subheader("Batch Scoring & Budget-Capped Top-K Campaign")
        b1, b2 = st.columns([1.5, 1.0])
        uploaded_file = b1.file_uploader("Upload Cell2Cell Customer CSV", type=["csv"])
        load_sample = b2.button("Load 500-Row Sample from Cell2Cell", use_container_width=True)

        if uploaded_file is not None:
            st.session_state["batch_df"] = pd.read_csv(uploaded_file)
        elif load_sample:
            sample_path = ROOT_DIR / DATA_PATH
            if sample_path.exists():
                full_sample = pd.read_csv(sample_path).sample(n=500, random_state=RANDOM_STATE).reset_index(drop=True)
                st.session_state["batch_df"] = full_sample
            else:
                st.error(f"Dataset not found at {sample_path}")

        batch_df: pd.DataFrame | None = st.session_state.get("batch_df")
        if batch_df is not None and not batch_df.empty:
            top_k_pct = st.slider("Target Top-K% Highest-Risk Customers", min_value=5, max_value=100, value=30, step=5)
            log_to_store = st.checkbox("Log scored batch to SQLite Monitoring Store", value=False)

            if st.button("Run Batch Scoring", type="primary"):
                t0 = time.perf_counter()
                X_batch = prepare_inference_df(batch_df, bundle["feature_columns"])
                X_proc = bundle["preprocessor"].transform(X_batch)
                probs = bundle["model"].predict_proba(X_proc)[:, 1]
                total_ms = (time.perf_counter() - t0) * 1000.0

                n_rows = len(batch_df)
                n_target = min(n_rows, max(1, int(round((top_k_pct / 100.0) * n_rows))))
                order = np.argsort(-probs, kind="mergesort")
                cutoff_prob = float(probs[order[n_target - 1]])
                target_flags = np.zeros(n_rows, dtype=bool)
                target_flags[order[:n_target]] = True

                rows_out = []
                store_batch = []
                for idx in range(n_rows):
                    raw_row = batch_df.iloc[idx].to_dict()
                    rev = float(pd.to_numeric(raw_row.get("MonthlyRevenue"), errors="coerce") or 0.0)
                    tenure = pd.to_numeric(raw_row.get("MonthsInService"), errors="coerce")
                    roi_info = calculate_customer_roi(
                        monthly_revenue=rev,
                        tenure=None if pd.isna(tenure) else float(tenure),
                        contact_cost=CONTACT_COST_INR,
                        success_rate=OFFER_SUCCESS_RATE,
                    )
                    prob = float(probs[idx])
                    targeted = bool(target_flags[idx])
                    expected_saved = prob * roi_info["ltv"] * OFFER_SUCCESS_RATE
                    risk_level = "HIGH" if prob >= 0.70 else ("MEDIUM" if targeted else "LOW")
                    cust_id = str(raw_row.get("CustomerID", f"ROW_{idx}"))

                    rows_out.append(
                        {
                            "CustomerID": cust_id,
                            "ChurnProbability": prob,
                            "TargetFlag": targeted,
                            "RiskLevel": risk_level,
                            "Segment": roi_info["segment"],
                            "MonthlyRevenueUSD": rev,
                            "LTV_INR": roi_info["ltv"],
                            "InterventionCostINR": roi_info["retention_cost"],
                            "ExpectedGrossSavedINR": expected_saved,
                            "ExpectedNetProfitINR": expected_saved - roi_info["retention_cost"],
                        }
                    )
                    if log_to_store:
                        store_batch.append(
                            {
                                "customer_id": cust_id,
                                "payload": {**raw_row, **X_batch.iloc[idx].to_dict()},
                                "churn_prob": prob,
                                "will_churn": targeted,
                                "risk_level": risk_level,
                                "recommended_cutoff": cutoff_prob,
                                "ltv_inr": roi_info["ltv"],
                                "intervention_cost_inr": roi_info["retention_cost"],
                                "expected_roi": roi_info["roi"],
                                "latency_ms": total_ms / n_rows,
                                "model_version": MODEL_VERSION,
                            }
                        )

                if log_to_store and store_batch:
                    store.log_batch_predictions(store_batch)

                scored_df = pd.DataFrame(rows_out).sort_values("ChurnProbability", ascending=False).reset_index(drop=True)
                targeted_df = scored_df[scored_df["TargetFlag"]]
                tot_inv = float(targeted_df["InterventionCostINR"].sum())
                tot_saved = float(targeted_df["ExpectedGrossSavedINR"].sum())
                tot_net = tot_saved - tot_inv
                tot_roi = tot_net / tot_inv if tot_inv > 0 else 0.0

                st.session_state["batch_scored_df"] = scored_df
                st.session_state["batch_summary"] = {
                    "targeted_count": n_target,
                    "cutoff_prob": cutoff_prob,
                    "tot_inv": tot_inv,
                    "tot_saved": tot_saved,
                    "tot_net": tot_net,
                    "tot_roi": tot_roi,
                    "total_ms": total_ms,
                }

            scored_df = st.session_state.get("batch_scored_df")
            bsum = st.session_state.get("batch_summary")
            if scored_df is not None and bsum is not None:
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Targeted Customers", f"{bsum['targeted_count']:,} / {len(scored_df):,}", delta=f"Cutoff: {bsum['cutoff_prob']:.3f}")
                c2.metric("Total Investment", f"Rs {bsum['tot_inv']:,.0f}")
                c3.metric("Expected Gross Saved", f"Rs {bsum['tot_saved']:,.0f}")
                c4.metric("Expected Net Profit", f"Rs {bsum['tot_net']:,.0f}")
                c5.metric("Expected Campaign ROI", f"{bsum['tot_roi']:.2f}x", delta=f"{bsum['total_ms']:.1f} ms")

                st.dataframe(scored_df.head(100), use_container_width=True)
                campaign_csv = scored_df[scored_df["TargetFlag"]].to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Campaign List (CSV)",
                    data=campaign_csv,
                    file_name=f"cell2cell_top_{top_k_pct}pct_campaign.csv",
                    mime="text/csv",
                )

    # ---------------- TAB 3: MODEL MONITORING & DRIFT ----------------
    with tab3:
        st.subheader("Live Prediction Telemetry & Drift Monitoring")
        summary = store.get_metrics_summary()
        recent = store.get_recent_predictions(limit=500)
        drift = compute_drift_report(records=recent, reference_profile=bundle["reference_profile"], min_samples=20)

        status = drift["overall_status"]
        if status == "OK":
            st.success(f"Drift Status: {status} (Sample size: {drift['sample_count']})")
        elif status == "WARN":
            st.warning(f"Drift Status: {status} — Moderate shift detected (Sample size: {drift['sample_count']})")
        elif status == "ALERT":
            st.error(f"Drift Status: {status} — Significant drift detected (Sample size: {drift['sample_count']})")
        else:
            st.info(f"Drift Status: {status} — {drift.get('message', '')}")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Logged Predictions", f"{summary['total_predictions']:,}")
        m2.metric("Flagged Rate", f"{summary['flag_rate']:.1%}", delta=f"{summary['flagged_count']:,} flagged")
        m3.metric("Avg Predicted Churn", f"{summary['avg_churn_prob']:.1%}")
        m4.metric("Mean / P95 Latency", f"{summary['avg_latency_ms']:.1f} ms", delta=f"P95: {summary['p95_latency_ms']:.1f} ms")
        m5.metric("Delayed Outcomes", f"{summary['outcomes_recorded']:,}")

        if drift["prediction_drift"] is not None:
            st.plotly_chart(build_score_shift_figure(drift["prediction_drift"]), use_container_width=True)

            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**Numeric Feature Drift (PSI & KS)**")
                st.dataframe(pd.DataFrame(drift["numeric_drift"]).head(15), use_container_width=True)
            with d2:
                st.markdown("**Categorical Feature Drift (PSI & TVD)**")
                st.dataframe(pd.DataFrame(drift["categorical_drift"]).head(15), use_container_width=True)

        if drift.get("delayed_outcomes"):
            out = drift["delayed_outcomes"]
            st.divider()
            st.markdown("### Delayed Ground-Truth Outcomes")
            o1, o2, o3, o4, o5 = st.columns(5)
            o1.metric("Realized Churn Rate", f"{out['realized_churn_rate']:.1%}")
            o2.metric("Realized Precision / Recall", f"{out['precision']:.2f} / {out['recall']:.2f}")
            o3.metric("Realized Brier Score", f"{out['brier_score']:.4f}")
            o4.metric(
                "Offer Acceptance Rate",
                f"{out['realized_acceptance_rate']:.1%}" if out["realized_acceptance_rate"] is not None else "N/A",
            )
            o5.metric("Realized ROI vs Expected", f"{out['realized_roi']:.2f}x", delta=f"Expected avg: {out['avg_expected_roi']:.2f}x")


if __name__ == "__main__":
    render_dashboard()
