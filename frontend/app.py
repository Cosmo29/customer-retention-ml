"""3-Tab CRM & Retention Intelligence Dashboard for Cell2Cell churn prediction (USD).

Run with: .venv\\Scripts\\streamlit.exe run frontend/app.py
"""

from __future__ import annotations

import html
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
    DATA_PATH,
    PERSUADABLE_LOWER_PROB,
    PERSUADABLE_UPPER_PROB,
    RANDOM_STATE,
    RECOMMENDED_TOPK,
)
from backend.core.data_loader import prepare_inference_df
from backend.models.classifier import explain_single_prediction, warm_shap_explainers
from backend.monitoring.drift import compute_drift_report
from backend.utils.business_metrics import (
    assign_treatment_group,
    calculate_customer_roi,
    classify_uplift_quadrant,
    get_retention_strategy,
)
from backend.utils.store import DEFAULT_MODEL_VERSION, PredictionStore

ARTIFACT_PATH = ROOT_DIR / "artifacts" / "churn_model.joblib"
PRO_VS_REA_FIG = ROOT_DIR / "docs" / "figures" / "proactive_vs_reactive.png"
MODEL_VERSION = DEFAULT_MODEL_VERSION

COLOR_PRIMARY = "#1E40AF"
COLOR_AMBER = "#D97706"
COLOR_ORANGE = "#EA580C"

FRIENDLY_FEATURE_NAMES: dict[str, str] = {
    "CurrentEquipmentDays": "Phone Age (Days)",
    "MonthsInService": "Months as Customer",
    "PercChangeMinutes": "Usage Change (%)",
    "PercChangeRevenues": "Bill Change (%)",
    "MonthlyMinutes": "Monthly Minutes",
    "MonthlyRevenue": "Monthly Bill ($)",
    "TotalRecurringCharge": "Base Plan Charge ($)",
    "UniqueSubs": "Lines on Account",
    "ActiveSubs": "Active Lines",
    "equipment_age_years": "Phone Age (Years)",
    "AgeHH1": "Customer Age",
    "CustomerCareCalls": "Support Calls",
    "DroppedCalls": "Dropped Calls",
    "BlockedCalls": "Blocked Calls",
    "DroppedBlockedCalls": "Dropped & Blocked Calls",
    "drop_block_rate": "Call Failure Rate",
    "OverageMinutes": "Overage Minutes",
    "RoamingCalls": "Roaming Calls",
    "RetentionCalls": "Past Save-Desk Calls",
    "RetentionOffersAccepted": "Past Offers Accepted",
    "MadeCallToRetentionTeam": "Called Save Desk",
    "made_retention_call": "Called Save Desk",
    "HandsetPrice": "Phone Price ($)",
    "HandsetRefurbished": "Refurbished Phone",
    "HandsetWebCapable": "Web-Capable Phone",
    "Homeownership": "Homeowner",
    "NewCellphoneUser": "New Cell User",
    "NotNewCellphoneUser": "Existing Cell User",
    "ChildrenInHH": "Children in Home",
    "ServiceArea": "Service Area",
    "CreditRating": "Credit Tier",
    "revenue_per_minute": "Cost per Minute ($)",
    "care_calls_per_month": "Support Calls / Month",
    "care_call_rate": "Support Calls / Month",
    "overage_ratio": "Overage Share",
    "recurring_vs_total_rev": "Bill Spike Above Base ($)",
    "inbound_outbound_ratio": "Inbound / Outbound Ratio",
    "peak_offpeak_ratio": "Peak / Off-Peak Ratio",
    "equipment_to_tenure_ratio": "Phone Age / Tenure Ratio",
    "calls_per_minute": "Calls per Minute",
    "ServiceArea_target_enc": "Service Area Churn Index",
}

DEMO_PERSONAS: dict[str, dict[str, Any]] = {
    "Persuadable High-Value": {
        "CustomerID": "CRM_VIP_104",
        "MonthlyRevenue": 115.0,
        "TotalRecurringCharge": 85.0,
        "MonthlyMinutes": 620.0,
        "PercChangeMinutes": -140.0,
        "MonthsInService": 14.0,
        "CurrentEquipmentDays": 620.0,
        "CustomerCareCalls": 4.0,
        "DroppedCalls": 6.0,
        "BlockedCalls": 2.0,
        "DroppedBlockedCalls": 8.0,
        "HandsetPrice": "200",
        "ServiceArea": "NYCBRO917",
        "UniqueSubs": 2,
        "AgeHH1": 36.0,
        "CreditRating": "3-Good",
        "MadeCallToRetentionTeam": "Yes",
        "RetentionCalls": 1,
        "RetentionOffersAccepted": 0,
    },
    "Sure-Thing Loyal": {
        "CustomerID": "CRM_LOYAL_208",
        "MonthlyRevenue": 68.0,
        "TotalRecurringCharge": 65.0,
        "MonthlyMinutes": 510.0,
        "PercChangeMinutes": 35.0,
        "MonthsInService": 48.0,
        "CurrentEquipmentDays": 180.0,
        "CustomerCareCalls": 0.0,
        "DroppedCalls": 1.0,
        "BlockedCalls": 0.0,
        "DroppedBlockedCalls": 1.0,
        "HandsetPrice": "300",
        "ServiceArea": "SEAPOR503",
        "UniqueSubs": 3,
        "AgeHH1": 44.0,
        "CreditRating": "1-Highest",
        "MadeCallToRetentionTeam": "No",
        "RetentionCalls": 0,
        "RetentionOffersAccepted": 0,
    },
    "High-Friction Watchlist": {
        "CustomerID": "CRM_RISK_319",
        "MonthlyRevenue": 42.0,
        "TotalRecurringCharge": 35.0,
        "MonthlyMinutes": 110.0,
        "PercChangeMinutes": -260.0,
        "MonthsInService": 9.0,
        "CurrentEquipmentDays": 980.0,
        "CustomerCareCalls": 7.0,
        "DroppedCalls": 11.0,
        "BlockedCalls": 4.0,
        "DroppedBlockedCalls": 15.0,
        "HandsetPrice": "Unknown",
        "ServiceArea": "PITHOM412",
        "UniqueSubs": 1,
        "AgeHH1": 27.0,
        "CreditRating": "5-Low",
        "MadeCallToRetentionTeam": "Yes",
        "RetentionCalls": 2,
        "RetentionOffersAccepted": 0,
    },
    "Inbound Save-Desk Caller": {
        "CustomerID": "CRM_DESK_412",
        "MonthlyRevenue": 88.0,
        "TotalRecurringCharge": 75.0,
        "MonthlyMinutes": 430.0,
        "PercChangeMinutes": -95.0,
        "MonthsInService": 22.0,
        "CurrentEquipmentDays": 540.0,
        "CustomerCareCalls": 3.5,
        "DroppedCalls": 4.5,
        "BlockedCalls": 1.5,
        "DroppedBlockedCalls": 6.0,
        "HandsetPrice": "150",
        "ServiceArea": "DALFTW817",
        "UniqueSubs": 2,
        "AgeHH1": 39.0,
        "CreditRating": "2-High",
        "MadeCallToRetentionTeam": "Yes",
        "RetentionCalls": 1,
        "RetentionOffersAccepted": 0,
    },
}

UPLIFT_DISPLAY: dict[str, dict[str, str]] = {
    "PERSUADABLE": {
        "label": "Worth Saving",
        "badge_class": "pill-amber",
        "action": "Send Retention Offer",
        "summary": "30%–75% risk band: targeted offer yields positive net profit.",
    },
    "SURE_THING": {
        "label": "Safe / Loyal",
        "badge_class": "pill-blue",
        "action": "No Discount Needed",
        "summary": "Under 30% risk: keep in standard nurture to save promo budget.",
    },
    "LOST_CAUSE": {
        "label": "Extreme Risk",
        "badge_class": "pill-red",
        "action": "Escalate / Root-Cause Review",
        "summary": "Over 75% risk: route to specialist review instead of promo credit.",
    },
}


@st.cache_resource
def load_model_bundle() -> dict[str, Any] | None:
    """Load the frozen dual-mode Cell2Cell model bundle and warm fold-0 SHAP explainers."""
    if ARTIFACT_PATH.exists():
        loaded = joblib.load(ARTIFACT_PATH)
        warm_shap_explainers(loaded, max_folds=1)
        return loaded
    return None


@st.cache_resource
def get_prediction_store() -> PredictionStore:
    """Return shared SQLite PredictionStore instance."""
    return PredictionStore()


@st.cache_data(show_spinner=False)
def load_crm_directory(limit: int = 200) -> pd.DataFrame:
    """Load a representative sample of Cell2Cell accounts for CRM lookup."""
    data_path = ROOT_DIR / DATA_PATH
    if not data_path.exists():
        return pd.DataFrame(list(DEMO_PERSONAS.values()))
    df = pd.read_csv(data_path)
    if len(df) > limit:
        df = df.sample(n=limit, random_state=RANDOM_STATE)
    return df.reset_index(drop=True)


def get_active_mode_bundle(bundle: dict[str, Any], mode: str) -> dict[str, Any]:
    """Select proactive or reactive sub-bundle cleanly."""
    modes = bundle.get("modes", {})
    if mode in modes:
        return modes[mode]
    return bundle


def resolve_recommended_cutoff(mode_bundle: dict[str, Any]) -> float:
    """Resolve Top-30% probability cutoff from bundle summary."""
    rec_k = float(mode_bundle.get("recommended_topk", RECOMMENDED_TOPK))
    for row in mode_bundle.get("topk_test_summary", []):
        if abs(float(row.get("k_fraction", -1.0)) - rec_k) < 1e-6:
            return float(row["cutoff_probability"])
    return float(mode_bundle.get("optimal_threshold", 0.35))


def humanize_feature_name(raw_name: str) -> str:
    """Translate raw Cell2Cell column or transformer feature names into plain English."""
    clean = str(raw_name)
    for prefix in ("num__", "cat__", "remainder__"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
    if clean in FRIENDLY_FEATURE_NAMES:
        return FRIENDLY_FEATURE_NAMES[clean]
    if "_" in clean:
        base, val = clean.split("_", 1)
        if base in FRIENDLY_FEATURE_NAMES:
            return f"{FRIENDLY_FEATURE_NAMES[base]}: {val}"
    return clean


def _coerce_float(value: Any, default: float = 0.0) -> float:
    parsed = pd.to_numeric(value, errors="coerce")
    return default if pd.isna(parsed) else float(parsed)


def _coerce_int(value: Any, default: int = 0) -> int:
    parsed = pd.to_numeric(value, errors="coerce")
    return default if pd.isna(parsed) else int(round(float(parsed)))


def inject_crm_styles() -> None:
    """Inject compact CRM layout spacing, typography, and card CSS."""
    st.markdown(
        "\n".join(
            [
                "<style>",
                "@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');",
                "html, body, [class*='css'] { font-family: 'Fira Sans', system-ui, -apple-system, sans-serif; }",
                ".block-container { padding-top: 1.4rem; padding-bottom: 1.5rem; }",
                ".top-title { font-size: 1.5rem; font-weight: 700; color: #0F172A; margin: 0; line-height: 1.2; }",
                ".top-sub { font-size: 0.88rem; color: #475569; margin: 2px 0 0 0; }",
                ".crm-card { background: #FFFFFF; border: 1px solid #DBEAFE; border-radius: 10px; padding: 14px 16px; margin-bottom: 10px; }",
                ".crm-card-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; }",
                ".crm-id { font-family: 'Fira Code', monospace; font-size: 1.0rem; font-weight: 600; color: #1E3A8A; }",
                ".crm-mini-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }",
                ".crm-stat { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 7px 10px; }",
                ".crm-stat-label { font-size: 0.74rem; color: #475569; }",
                ".crm-stat-value { font-family: 'Fira Code', monospace; font-size: 0.94rem; font-weight: 600; color: #0F172A; }",
                ".pill { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }",
                ".pill-blue { background: #DBEAFE; color: #1E40AF; }",
                ".pill-amber { background: #FEF3C7; color: #92400E; }",
                ".pill-red { background: #FEE2E2; color: #991B1B; }",
                ".pill-slate { background: #E2E8F0; color: #334155; }",
                ".decision-box { border-radius: 10px; padding: 12px 14px; margin-top: 6px; border: 1px solid #DBEAFE; border-left: 4px solid #1E40AF; background: #F8FAFC; }",
                ".decision-title { font-size: 0.98rem; font-weight: 700; color: #0F172A; margin-bottom: 2px; }",
                ".decision-copy { font-size: 0.86rem; color: #334155; margin: 0; }",
                "</style>",
            ]
        ),
        unsafe_allow_html=True,
    )


def build_risk_gauge_figure(churn_prob: float) -> go.Figure:
    """Create a compact colorblind-safe churn risk gauge highlighting the 30%-75% target zone."""
    pct = float(churn_prob) * 100.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 32, "color": "#0F172A"}},
            title={"text": "Chance of Leaving", "font": {"size": 13, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": COLOR_PRIMARY, "thickness": 0.30},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, PERSUADABLE_LOWER_PROB * 100], "color": "#EFF6FF"},
                    {"range": [PERSUADABLE_LOWER_PROB * 100, PERSUADABLE_UPPER_PROB * 100], "color": "#FEF3C7"},
                    {"range": [PERSUADABLE_UPPER_PROB * 100, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": COLOR_AMBER, "width": 3},
                    "thickness": 0.78,
                    "value": PERSUADABLE_LOWER_PROB * 100,
                },
            },
        )
    )
    fig.update_layout(height=205, margin=dict(l=18, r=18, t=34, b=4))
    return fig


def build_shap_figure(drivers: list[dict[str, Any]]) -> go.Figure:
    """Create colorblind-safe Plotly horizontal bar chart for plain-English SHAP drivers."""
    ordered = list(reversed(drivers))
    features = [humanize_feature_name(item["feature"]) for item in ordered]
    values = [float(item["shap_value"]) for item in ordered]
    colors = [COLOR_ORANGE if v > 0 else COLOR_PRIMARY for v in values]
    directions = ["Increases churn risk" if v > 0 else "Lowers churn risk" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            customdata=directions,
            hovertemplate="<b>%{y}</b><br>%{customdata}: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1, line_color="#94A3B8")
    fig.update_layout(
        title=dict(text="Top Risk Drivers (Orange = Higher, Blue = Lower)", font=dict(size=14)),
        xaxis_title="Impact on Churn Risk",
        yaxis_title="",
        height=300,
        margin=dict(l=10, r=48, t=42, b=32),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False),
        yaxis=dict(showgrid=False),
    )
    return fig


def build_score_shift_figure(pred_drift: dict[str, Any]) -> go.Figure:
    """Create Plotly grouped bar chart comparing training OOF vs live score distributions."""
    edges = pred_drift["bin_edges"]
    labels = [f"{edges[i]:.0%}-{edges[i + 1]:.0%}" for i in range(len(edges) - 1)]
    ref_pct = [p * 100.0 for p in pred_drift["reference_bin_proportions"]]
    curr_pct = [p * 100.0 for p in pred_drift["current_bin_proportions"]]

    fig = go.Figure(
        data=[
            go.Bar(name="Training Baseline", x=labels, y=ref_pct, marker_color="#94A3B8"),
            go.Bar(name="Recent Live Scores", x=labels, y=curr_pct, marker_color=COLOR_PRIMARY),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Predicted Churn Risk Distribution vs. Training Baseline",
        xaxis_title="Churn Risk Band",
        yaxis_title="Share of Customers (%)",
        height=310,
        margin=dict(l=20, r=20, t=42, b=36),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
    )
    return fig


def build_batch_quadrant_figure(scored_df: pd.DataFrame) -> go.Figure:
    """Create horizontal comparison chart of Uplift Quadrants in the scored batch."""
    counts = [
        ("Safe / Loyal (<30%)", int((scored_df["UpliftSegment"] == "SURE_THING").sum()), COLOR_PRIMARY),
        ("Worth Saving (30–75%)", int((scored_df["UpliftSegment"] == "PERSUADABLE").sum()), COLOR_AMBER),
        ("Extreme Risk (>75%)", int((scored_df["UpliftSegment"] == "LOST_CAUSE").sum()), COLOR_ORANGE),
    ]
    total = max(1, len(scored_df))
    fig = go.Figure(
        go.Bar(
            x=[c[1] for c in counts],
            y=[c[0] for c in counts],
            orientation="h",
            marker_color=[c[2] for c in counts],
            text=[f"{c[1]:,} ({c[1] / total:.0%})" for c in counts],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title="Customer Groups in Batch",
        xaxis_title="Customers",
        yaxis_title="",
        height=245,
        margin=dict(l=10, r=60, t=38, b=28),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
    )
    return fig


def build_batch_economics_figure(
    targeted_spend: float,
    targeted_profit: float,
    blanket_spend: float,
    blanket_profit: float,
) -> go.Figure:
    """Compare selected targeting policy spend & net profit against offering everyone a discount."""
    categories = ["Campaign Spend", "Expected Net Profit"]
    fig = go.Figure(
        data=[
            go.Bar(
                name="Offer Everyone (Blanket)",
                x=categories,
                y=[blanket_spend, blanket_profit],
                marker_color="#94A3B8",
                text=[f"${blanket_spend:,.0f}", f"${blanket_profit:,.0f}"],
                textposition="outside",
            ),
            go.Bar(
                name="Selected Policy",
                x=categories,
                y=[targeted_spend, targeted_profit],
                marker_color=COLOR_PRIMARY,
                text=[f"${targeted_spend:,.0f}", f"${targeted_profit:,.0f}"],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Spend & Profit vs. Discounting Everyone",
        yaxis_title="USD ($)",
        height=245,
        margin=dict(l=10, r=20, t=38, b=28),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
    )
    return fig


def score_single_customer(
    payload: dict[str, Any],
    mode_bundle: dict[str, Any],
    active_mode: str,
    recommended_cutoff: float,
    contact_cost_usd: float,
    success_rate: float,
) -> dict[str, Any]:
    """Score one customer row, explain SHAP drivers, and compute USD retention strategy."""
    t0 = time.perf_counter()
    X_inf = prepare_inference_df([payload], mode_bundle["feature_columns"])
    X_proc = mode_bundle["preprocessor"].transform(X_inf)
    churn_prob = float(mode_bundle["model"].predict_proba(X_proc)[0, 1])
    drivers = explain_single_prediction(mode_bundle, X_inf, top_n=5, fast_single_fold=True)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    will_churn = bool(churn_prob >= recommended_cutoff)
    rev = _coerce_float(payload.get("MonthlyRevenue"), 0.0)
    tenure = _coerce_float(payload.get("MonthsInService"), 12.0)
    strategy = get_retention_strategy(
        monthly_revenue=rev,
        churn_prob=churn_prob,
        tenure=tenure,
        mode=active_mode,
        threshold=recommended_cutoff,
        contact_cost=contact_cost_usd,
        success_rate=success_rate,
    )
    return {
        "payload": payload,
        "logged_payload": {**payload, **X_inf.iloc[0].to_dict()},
        "churn_prob": churn_prob,
        "will_churn": will_churn,
        "strategy": strategy,
        "drivers": drivers,
        "latency_ms": latency_ms,
    }


def render_compact_customer_card(
    payload: dict[str, Any],
    strategy: dict[str, Any],
    actual_label: str | None = None,
) -> None:
    """Render a compact 3-metric CRM header card; extra details live in a separate expander."""
    cust_id = html.escape(str(payload.get("CustomerID", "N/A")))
    segment = html.escape(str(strategy["segment"]))
    uplift_info = UPLIFT_DISPLAY.get(strategy["uplift_segment"], UPLIFT_DISPLAY["PERSUADABLE"])
    badge_html = f'<span class="pill {uplift_info["badge_class"]}">{html.escape(uplift_info["label"])}</span>'
    actual_badge = ""
    if actual_label in {"Yes", "No"}:
        actual_text = "Historical: Churned" if actual_label == "Yes" else "Historical: Stayed"
        actual_badge = f' <span class="pill pill-slate">{actual_text}</span>'

    rev = _coerce_float(payload.get("MonthlyRevenue"), 0.0)
    tenure = _coerce_int(payload.get("MonthsInService"), 0)
    equip_days = _coerce_int(payload.get("CurrentEquipmentDays"), 0)

    card_html = "\n".join(
        [
            '<div class="crm-card">',
            '<div class="crm-card-header">',
            f'<div><span class="crm-id">{cust_id}</span> <span class="pill pill-slate" style="margin-left:6px;">{segment}</span>{actual_badge}</div>',
            f"<div>{badge_html}</div>",
            "</div>",
            '<div class="crm-mini-grid">',
            f'<div class="crm-stat"><div class="crm-stat-label">Monthly Bill</div><div class="crm-stat-value">${rev:,.2f}</div></div>',
            f'<div class="crm-stat"><div class="crm-stat-label">Tenure</div><div class="crm-stat-value">{tenure} mos</div></div>',
            f'<div class="crm-stat"><div class="crm-stat-label">Phone Age</div><div class="crm-stat-value">{equip_days:,} days</div></div>',
            "</div>",
            "</div>",
        ]
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_dashboard() -> None:
    """Render the 3-tab CRM-first dual-mode USD Cell2Cell Retention & Drift platform."""
    st.set_page_config(page_title="Cell2Cell Retention CRM (USD)", layout="wide")
    inject_crm_styles()

    bundle = load_model_bundle()
    if not bundle:
        st.error("No trained model found at `artifacts/churn_model.joblib`. Run `scripts/train.py` first.")
        st.stop()

    store = get_prediction_store()
    crm_df = load_crm_directory(limit=200)

    # ---------------- MINIMAL SIDEBAR ----------------
    with st.sidebar:
        st.header("Workflow")
        mode_label = st.radio(
            "Team Mode",
            options=["Proactive Outbound", "Reactive Save Desk"],
            index=0,
            help=(
                "Proactive: scores everyone before they call ($2 contact, 25% save rate). "
                "Reactive: uses inbound save-desk history ($5 agent cost, 35% save rate)."
            ),
        )
        active_mode = "reactive" if mode_label == "Reactive Save Desk" else "proactive"
        mode_bundle = get_active_mode_bundle(bundle, active_mode)
        contact_cost_usd = float(mode_bundle.get("contact_cost_usd", 2.0))
        success_rate = float(mode_bundle.get("success_rate", 0.25))
        recommended_cutoff = resolve_recommended_cutoff(mode_bundle)

        st.caption(f"Cost: `${contact_cost_usd:.2f}` · Save rate: `{success_rate:.0%}` · Target: `{PERSUADABLE_LOWER_PROB:.0%}–{PERSUADABLE_UPPER_PROB:.0%}`")

        with st.expander("How Risk Groups Work", expanded=False):
            st.markdown(
                "- **Safe (<30%):** Likely to stay. Skip discounts.\n"
                "- **Worth Saving (30–75%):** Best ROI for retention offers.\n"
                "- **Extreme Risk (>75%):** Escalate instead of burning credits."
            )

    test_metrics = mode_bundle["test_metrics"]
    topk_30 = next(
        (r for r in mode_bundle.get("topk_test_summary", []) if abs(float(r.get("k_fraction", 0)) - 0.30) < 1e-6),
        None,
    )
    pers_ev = next(
        (r for r in mode_bundle.get("persuadables_test_summary", []) if r.get("strategy") == "Persuadables (+EV in band)"),
        None,
    )

    # ---------------- COMPACT TOP BAR (DETAILS HIDDEN IN POPOVER) ----------------
    h1, h2 = st.columns([3.2, 1.1])
    with h1:
        st.markdown(
            "\n".join(
                [
                    '<div class="top-title">Cell2Cell Retention CRM</div>',
                    f'<p class="top-sub">Active mode: <strong>{html.escape(mode_label)}</strong></p>',
                ]
            ),
            unsafe_allow_html=True,
        )
    with h2:
        with st.popover("Model Benchmarks", width="stretch"):
            if pers_ev:
                st.metric("Target-Zone Net Profit (Test)", f"${pers_ev['expected_net_profit_usd']:,.0f}", delta=f"{pers_ev['roi']:.2f}x ROI")
                st.metric("Promo Spend Saved", f"${pers_ev['spend_saved_vs_blanket_usd']:,.0f}", delta="vs. discounting everyone")
            st.metric("Model ROC-AUC", f"{test_metrics['roc_auc']:.3f}", delta=f"Top-30% Lift: {topk_30['lift_vs_random']:.2f}x" if topk_30 else None)

    tab1, tab2, tab3 = st.tabs(
        [
            "Customer Profile",
            "Campaign List",
            "Monitoring & Drift",
        ]
    )

    # ---------------- TAB 1: CLEAN 2-COLUMN CRM WORKSPACE ----------------
    with tab1:
        sel1, sel2, sel3 = st.columns([1.0, 2.0, 0.7])
        source_choice = sel1.selectbox(
            "Customer Source",
            options=["Quick Demo Personas", "Live Directory (200)"],
            index=0,
        )

        selected_actual_churn: str | None = None
        if source_choice == "Quick Demo Personas":
            persona_name = sel2.selectbox("Customer", list(DEMO_PERSONAS.keys()), index=0)
            base_payload = dict(DEMO_PERSONAS[persona_name])
        else:
            row_labels = [
                f"{row['CustomerID']} — ${_coerce_float(row.get('MonthlyRevenue')):,.0f}/mo · "
                f"{_coerce_int(row.get('MonthsInService'))}m"
                for _, row in crm_df.iterrows()
            ]
            chosen_idx = sel2.selectbox(
                "Customer",
                options=list(range(len(row_labels))),
                format_func=lambda idx: row_labels[idx],
            )
            raw_row = crm_df.iloc[int(chosen_idx)].to_dict()
            selected_actual_churn = str(raw_row.get("Churn")) if pd.notna(raw_row.get("Churn")) else None
            base_payload = {
                k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                for k, v in raw_row.items()
                if k != "Churn"
            }

        with sel3:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            with st.popover("Options", width="stretch"):
                log_this_view = st.checkbox("Auto-log viewed scores", value=False)
                if st.button("Reset What-If", width="stretch"):
                    st.session_state.pop("crm_whatif_payload", None)
                    st.rerun()

        cust_key = f"{active_mode}:{base_payload.get('CustomerID')}"
        whatif_state = st.session_state.get("crm_whatif_payload")
        if whatif_state and whatif_state.get("_key") == cust_key:
            active_payload = whatif_state["payload"]
            is_whatif = True
        else:
            active_payload = base_payload
            is_whatif = False

        scored = score_single_customer(
            payload=active_payload,
            mode_bundle=mode_bundle,
            active_mode=active_mode,
            recommended_cutoff=recommended_cutoff,
            contact_cost_usd=contact_cost_usd,
            success_rate=success_rate,
        )

        if log_this_view and st.session_state.get("last_logged_key") != cust_key:
            store.log_prediction(
                customer_id=str(active_payload.get("CustomerID", "CRM_USER")),
                payload=scored["logged_payload"],
                churn_prob=scored["churn_prob"],
                will_churn=scored["will_churn"],
                risk_level=scored["strategy"]["risk_level"],
                recommended_cutoff=recommended_cutoff,
                ltv_usd=scored["strategy"]["ltv_usd"],
                intervention_cost_usd=scored["strategy"]["retention_cost_usd"],
                expected_roi=scored["strategy"]["expected_roi"],
                latency_ms=scored["latency_ms"],
                mode=active_mode,
                uplift_segment=scored["strategy"]["uplift_segment"],
                model_version=MODEL_VERSION,
            )
            st.session_state["last_logged_key"] = cust_key

        if is_whatif:
            st.info("Showing **What-If Simulation** values (use Options → Reset What-If to revert).")

        strategy = scored["strategy"]
        uplift_meta = UPLIFT_DISPLAY.get(strategy["uplift_segment"], UPLIFT_DISPLAY["PERSUADABLE"])

        left_col, right_col = st.columns([1.0, 1.15], gap="large")

        with left_col:
            render_compact_customer_card(active_payload, strategy, actual_label=selected_actual_churn)

            with st.expander("View Full Customer Details", expanded=False):
                d1, d2 = st.columns(2)
                d1.write(f"**Monthly Minutes:** {_coerce_float(active_payload.get('MonthlyMinutes')):,.0f}")
                d1.write(f"**Usage Change:** {_coerce_float(active_payload.get('PercChangeMinutes')):+.0f}%")
                d1.write(f"**Support Calls:** {_coerce_float(active_payload.get('CustomerCareCalls')):.1f} / mo")
                d1.write(
                    f"**Drop / Block Calls:** "
                    f"{_coerce_float(active_payload.get('DroppedCalls')) + _coerce_float(active_payload.get('BlockedCalls')):.1f}"
                )
                d2.write(f"**Service Area:** {active_payload.get('ServiceArea') or 'Unknown'}")
                d2.write(f"**Credit Tier:** {active_payload.get('CreditRating') or 'Unknown'}")
                d2.write(f"**Phone Price:** ${active_payload.get('HandsetPrice') or 'Unknown'}")
                d2.write(f"**Lines on Account:** {_coerce_int(active_payload.get('UniqueSubs'), 1)}")

            st.plotly_chart(build_risk_gauge_figure(scored["churn_prob"]), width="stretch")

            st.markdown(
                "\n".join(
                    [
                        '<div class="decision-box">',
                        f'<div class="decision-title">{html.escape(uplift_meta["action"])}</div>',
                        f'<p class="decision-copy">{html.escape(uplift_meta["summary"])}</p>',
                        "</div>",
                    ]
                ),
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("12m Value", f"${strategy['ltv_usd']:,.0f}")
            m2.metric("Offer Cost", f"${strategy['retention_cost_usd']:,.2f}")
            m3.metric("Net Profit", f"${strategy['expected_net_profit_usd']:,.0f}", delta=f"{strategy['expected_roi']:.1f}x ROI")

            with st.expander("View Retention Playbook", expanded=False):
                for act in strategy["recommended_actions"]:
                    st.markdown(f"- {act}")

        with right_col:
            st.plotly_chart(build_shap_figure(scored["drivers"]), width="stretch")

            with st.expander("Test Custom Data / What-If Simulator", expanded=False):
                with st.form("crm_whatif_form"):
                    w1, w2 = st.columns(2)
                    with w1:
                        wi_rev = st.number_input("Monthly Bill ($)", min_value=-20.0, max_value=2000.0, value=_coerce_float(active_payload.get("MonthlyRevenue"), 62.5), step=2.5)
                        wi_rec = st.number_input("Base Plan ($)", min_value=-20.0, max_value=1000.0, value=_coerce_float(active_payload.get("TotalRecurringCharge"), 55.0), step=2.5)
                        wi_mins = st.number_input("Monthly Minutes", min_value=0.0, max_value=10000.0, value=_coerce_float(active_payload.get("MonthlyMinutes"), 380.0), step=20.0)
                        wi_pct_min = st.number_input("Usage Change (%)", min_value=-5000.0, max_value=5000.0, value=_coerce_float(active_payload.get("PercChangeMinutes"), 0.0), step=10.0)
                        wi_tenure = st.number_input("Tenure (Months)", min_value=1, max_value=120, value=max(1, _coerce_int(active_payload.get("MonthsInService"), 16)), step=1)
                    with w2:
                        wi_equip = st.number_input("Phone Age (Days)", min_value=0, max_value=3000, value=max(0, _coerce_int(active_payload.get("CurrentEquipmentDays"), 480)), step=15)
                        wi_care = st.number_input("Support Calls / mo", min_value=0.0, max_value=400.0, value=max(0.0, _coerce_float(active_payload.get("CustomerCareCalls"), 1.0)), step=0.5)
                        wi_drops = st.number_input(
                            "Drop + Block Calls",
                            min_value=0.0,
                            max_value=700.0,
                            value=max(0.0, _coerce_float(active_payload.get("DroppedCalls"), 1.0) + _coerce_float(active_payload.get("BlockedCalls"), 0.0)),
                            step=0.5,
                        )
                        handset_opts = ["Unknown", "10", "30", "60", "80", "100", "130", "150", "200", "250", "300", "400"]
                        curr_hp = str(active_payload.get("HandsetPrice") or "Unknown")
                        if curr_hp.endswith(".0"):
                            curr_hp = curr_hp[:-2]
                        wi_hp = st.selectbox("Phone Price ($)", handset_opts, index=handset_opts.index(curr_hp) if curr_hp in handset_opts else 0)
                        credit_opts = ["1-Highest", "2-High", "3-Good", "4-Medium", "5-Low", "6-VeryLow", "7-Lowest"]
                        curr_cr = str(active_payload.get("CreditRating") or "3-Good")
                        wi_cr = st.selectbox("Credit Tier", credit_opts, index=credit_opts.index(curr_cr) if curr_cr in credit_opts else 2)

                    wi_ret_calls = _coerce_int(active_payload.get("RetentionCalls"), 0)
                    wi_made_ret = str(active_payload.get("MadeCallToRetentionTeam") or "No")
                    if active_mode == "reactive":
                        rc1, rc2 = st.columns(2)
                        wi_made_ret = rc1.selectbox("Called Save Desk?", ["No", "Yes"], index=1 if wi_made_ret == "Yes" else 0)
                        wi_ret_calls = int(rc2.number_input("Past Save-Desk Calls", min_value=0, max_value=20, value=max(0, wi_ret_calls), step=1))

                    apply_whatif = st.form_submit_button("Run What-If Score", type="primary", width="stretch")

                if apply_whatif:
                    updated_payload = {
                        **base_payload,
                        "MonthlyRevenue": float(wi_rev),
                        "TotalRecurringCharge": float(wi_rec),
                        "MonthlyMinutes": float(wi_mins),
                        "PercChangeMinutes": float(wi_pct_min),
                        "MonthsInService": float(wi_tenure),
                        "CurrentEquipmentDays": float(wi_equip),
                        "CustomerCareCalls": float(wi_care),
                        "DroppedCalls": float(wi_drops),
                        "BlockedCalls": 0.0,
                        "DroppedBlockedCalls": float(wi_drops),
                        "HandsetPrice": wi_hp,
                        "CreditRating": wi_cr,
                        "MadeCallToRetentionTeam": wi_made_ret,
                        "RetentionCalls": int(wi_ret_calls),
                    }
                    st.session_state["crm_whatif_payload"] = {"_key": cust_key, "payload": updated_payload}
                    st.rerun()

            with st.expander("Record Outreach Result", expanded=False):
                with st.form("record_outcome_form"):
                    oc1, oc2, oc3 = st.columns(3)
                    actual_churn = oc1.selectbox("Outcome", [0, 1], format_func=lambda x: "Churned" if x == 1 else "Retained")
                    offer_sent = oc2.checkbox("Offer Sent?", value=scored["will_churn"])
                    offer_accepted = oc3.checkbox("Accepted?", value=False)
                    if st.form_submit_button("Save Outcome", width="stretch"):
                        treatment_grp = "TREATMENT" if scored["will_churn"] else "NONE"
                        pid = store.log_prediction(
                            customer_id=str(active_payload.get("CustomerID", "CRM_USER")),
                            payload=scored["logged_payload"],
                            churn_prob=scored["churn_prob"],
                            will_churn=scored["will_churn"],
                            risk_level=scored["strategy"]["risk_level"],
                            recommended_cutoff=recommended_cutoff,
                            ltv_usd=scored["strategy"]["ltv_usd"],
                            intervention_cost_usd=scored["strategy"]["retention_cost_usd"],
                            expected_roi=scored["strategy"]["expected_roi"],
                            latency_ms=scored["latency_ms"],
                            mode=active_mode,
                            uplift_segment=scored["strategy"]["uplift_segment"],
                            treatment_group=treatment_grp,
                            model_version=MODEL_VERSION,
                        )
                        if store.record_outcome(prediction_id=pid, actual_churn=actual_churn, offer_sent=offer_sent, offer_accepted=offer_accepted):
                            st.success(f"Saved outcome for prediction #{pid}.")

    # ---------------- TAB 2: COMPACT CAMPAIGN LIST ----------------
    with tab2:
        c_pol, c_cap, c_ab, c_src, c_run = st.columns([1.4, 0.9, 0.9, 1.1, 0.8])
        targeting_choice = c_pol.selectbox(
            "Who Gets an Offer?",
            options=["Worth-Saving Band (30–75% +EV)", "Top-K% Highest Risk"],
            index=0,
        )
        max_targets_val = int(
            c_cap.number_input(
                "Capacity Cap (0 = Unlimited)",
                min_value=0,
                max_value=50000,
                value=0,
                step=25,
                help="Max offers sent per cycle; ranks +EV persuadables by expected net profit.",
            )
        )
        holdout_pct = int(
            c_ab.slider(
                "A/B Control Holdout %",
                min_value=0,
                max_value=30,
                value=0,
                step=5,
                help="Deterministic holdout slice receiving no offer ($0 cost) to measure causal lift.",
            )
        )
        top_k_pct = 30
        if targeting_choice == "Top-K% Highest Risk":
            top_k_pct = st.slider("Target Top-K% Highest Risk", min_value=5, max_value=100, value=30, step=5)

        with c_src:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            with st.popover("Data & Options", width="stretch"):
                if st.button("Load 500-Customer Sample", width="stretch"):
                    sample_path = ROOT_DIR / DATA_PATH
                    if sample_path.exists():
                        st.session_state["batch_df"] = pd.read_csv(sample_path).sample(n=500, random_state=RANDOM_STATE).reset_index(drop=True)
                    else:
                        st.error(f"Dataset not found at {sample_path}")
                uploaded_file = st.file_uploader("Or Upload Custom CSV", type=["csv"])
                if uploaded_file is not None:
                    st.session_state["batch_df"] = pd.read_csv(uploaded_file)
                log_to_store = st.checkbox("Save batch to Live Monitoring", value=False)

        with c_run:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            run_batch = st.button("Score Batch", type="primary", width="stretch")

        if run_batch:
            batch_df: pd.DataFrame | None = st.session_state.get("batch_df")
            if batch_df is None or batch_df.empty:
                sample_path = ROOT_DIR / DATA_PATH
                if sample_path.exists():
                    batch_df = pd.read_csv(sample_path).sample(n=500, random_state=RANDOM_STATE).reset_index(drop=True)
                    st.session_state["batch_df"] = batch_df
            if batch_df is not None and not batch_df.empty:
                t0 = time.perf_counter()
                X_batch = prepare_inference_df(batch_df, mode_bundle["feature_columns"])
                X_proc = mode_bundle["preprocessor"].transform(X_batch)
                probs = mode_bundle["model"].predict_proba(X_proc)[:, 1]
                total_ms = (time.perf_counter() - t0) * 1000.0

                n_rows = len(batch_df)
                order = np.argsort(-probs, kind="mergesort")
                roi_list = []
                expected_nets = np.zeros(n_rows, dtype=float)
                for idx in range(n_rows):
                    raw_row = batch_df.iloc[idx].to_dict()
                    rev = float(pd.to_numeric(raw_row.get("MonthlyRevenue"), errors="coerce") or 0.0)
                    tenure = pd.to_numeric(raw_row.get("MonthsInService"), errors="coerce")
                    info = calculate_customer_roi(
                        monthly_revenue=rev,
                        tenure=None if pd.isna(tenure) else float(tenure),
                        contact_cost=contact_cost_usd,
                        success_rate=success_rate,
                    )
                    roi_list.append(info)
                    expected_nets[idx] = (float(probs[idx]) * info["ltv_usd"] * success_rate) - info["retention_cost_usd"]

                if targeting_choice.startswith("Worth-Saving"):
                    eligible = [
                        i
                        for i in range(n_rows)
                        if (PERSUADABLE_LOWER_PROB <= float(probs[i]) <= PERSUADABLE_UPPER_PROB)
                        and (expected_nets[i] > 0.0)
                    ]
                    eligible.sort(key=lambda i: expected_nets[i], reverse=True)
                    if max_targets_val > 0:
                        eligible = eligible[:max_targets_val]
                    selected_indices = set(eligible)
                    cutoff_prob = float(PERSUADABLE_LOWER_PROB)
                else:
                    n_target = min(n_rows, max(1, int(round((top_k_pct / 100.0) * n_rows))))
                    selected_indices = {int(i) for i in order[:n_target]}
                    cutoff_prob = float(probs[order[n_target - 1]])

                holdout_rate = holdout_pct / 100.0
                rows_out = []
                store_batch = []
                blanket_inv = 0.0
                blanket_saved = 0.0
                control_holdout_count = 0

                for idx in range(n_rows):
                    raw_row = batch_df.iloc[idx].to_dict()
                    roi_info = roi_list[idx]
                    prob = float(probs[idx])
                    uplift_seg = classify_uplift_quadrant(prob)
                    cust_id = str(raw_row.get("CustomerID", f"ROW_{idx}"))

                    if idx in selected_indices:
                        treatment_grp = (
                            assign_treatment_group(cust_id, holdout_rate=holdout_rate)
                            if holdout_rate > 0.0
                            else "TREATMENT"
                        )
                    else:
                        treatment_grp = "NONE"

                    targeted = treatment_grp == "TREATMENT"
                    if treatment_grp == "CONTROL_NO_OFFER":
                        control_holdout_count += 1
                        cost_usd = 0.0
                        expected_net = 0.0
                        expected_roi_i = 0.0
                    else:
                        cost_usd = float(roi_info["retention_cost_usd"])
                        expected_net = float(expected_nets[idx])
                        expected_roi_i = float(roi_info["roi"])

                    expected_saved = prob * roi_info["ltv_usd"] * success_rate
                    risk_level = (
                        "HIGH" if prob >= PERSUADABLE_UPPER_PROB else ("MEDIUM" if prob >= PERSUADABLE_LOWER_PROB else "LOW")
                    )
                    blanket_inv += roi_info["retention_cost_usd"]
                    blanket_saved += expected_saved

                    rows_out.append(
                        {
                            "CustomerID": cust_id,
                            "ChurnProbability": prob,
                            "TargetFlag": targeted,
                            "TreatmentGroup": treatment_grp,
                            "UpliftSegment": uplift_seg,
                            "GroupLabel": UPLIFT_DISPLAY[uplift_seg]["label"],
                            "Segment": roi_info["segment"],
                            "MonthlyRevenueUSD": float(pd.to_numeric(raw_row.get("MonthlyRevenue"), errors="coerce") or 0.0),
                            "InterventionCostUSD": cost_usd,
                            "ExpectedGrossSavedUSD": expected_saved if targeted else 0.0,
                            "ExpectedNetProfitUSD": expected_net,
                        }
                    )
                    if log_to_store:
                        store_batch.append(
                            {
                                "customer_id": cust_id,
                                "mode": active_mode,
                                "payload": {**raw_row, **X_batch.iloc[idx].to_dict()},
                                "churn_prob": prob,
                                "will_churn": targeted,
                                "risk_level": risk_level,
                                "uplift_segment": uplift_seg,
                                "treatment_group": treatment_grp,
                                "recommended_cutoff": cutoff_prob,
                                "ltv_usd": roi_info["ltv_usd"],
                                "intervention_cost_usd": cost_usd,
                                "expected_roi": expected_roi_i,
                                "latency_ms": total_ms / n_rows,
                                "model_version": MODEL_VERSION,
                            }
                        )

                if log_to_store and store_batch:
                    store.log_batch_predictions(store_batch)

                scored_df = pd.DataFrame(rows_out).sort_values("ChurnProbability", ascending=False).reset_index(drop=True)
                targeted_df = scored_df[scored_df["TargetFlag"]]
                tot_inv = float(targeted_df["InterventionCostUSD"].sum())
                tot_saved = float(targeted_df["ExpectedGrossSavedUSD"].sum())
                tot_net = tot_saved - tot_inv
                tot_roi = tot_net / tot_inv if tot_inv > 0 else 0.0

                st.session_state["batch_scored_df"] = scored_df
                st.session_state["batch_summary"] = {
                    "targeted_count": int(len(targeted_df)),
                    "control_holdout_count": control_holdout_count,
                    "cutoff_prob": cutoff_prob,
                    "tot_inv": tot_inv,
                    "blanket_inv": blanket_inv,
                    "blanket_net": blanket_saved - blanket_inv,
                    "spend_saved_vs_blanket": blanket_inv - tot_inv,
                    "tot_net": tot_net,
                    "tot_roi": tot_roi,
                    "total_ms": total_ms,
                }

        scored_df = st.session_state.get("batch_scored_df")
        bsum = st.session_state.get("batch_summary")
        if scored_df is not None and bsum is not None:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Customers to Contact",
                f"{bsum['targeted_count']:,} / {len(scored_df):,}",
                delta=f"Holdout Control: {bsum['control_holdout_count']:,}" if bsum["control_holdout_count"] > 0 else f"Cutoff: {bsum['cutoff_prob']:.0%}",
            )
            c2.metric("Campaign Budget", f"${bsum['tot_inv']:,.0f}", delta=f"Saved: ${bsum['spend_saved_vs_blanket']:,.0f}")
            c3.metric("Expected Net Profit", f"${bsum['tot_net']:,.0f}", delta=f"{bsum['tot_roi']:.2f}x ROI")
            c4.metric("Scoring Speed", f"{bsum['total_ms']:.0f} ms", delta=f"{len(scored_df):,} customers")

            chart_left, chart_right = st.columns(2)
            with chart_left:
                st.plotly_chart(build_batch_quadrant_figure(scored_df), width="stretch")
            with chart_right:
                st.plotly_chart(
                    build_batch_economics_figure(
                        targeted_spend=bsum["tot_inv"],
                        targeted_profit=bsum["tot_net"],
                        blanket_spend=bsum["blanket_inv"],
                        blanket_profit=bsum["blanket_net"],
                    ),
                    width="stretch",
                )

            dl_col, tbl_col = st.columns([1.0, 2.5])
            export_mask = scored_df["TargetFlag"] | (scored_df["TreatmentGroup"] == "CONTROL_NO_OFFER")
            campaign_csv = scored_df[export_mask].to_csv(index=False).encode("utf-8")
            dl_col.download_button(
                "Download Target List (CSV)",
                data=campaign_csv,
                file_name=f"cell2cell_{active_mode}_campaign.csv",
                mime="text/csv",
                width="stretch",
            )
            with tbl_col:
                with st.expander("View Scored Customer Table (Top 100)", expanded=False):
                    display_df = scored_df[
                        [
                            "CustomerID",
                            "ChurnProbability",
                            "TargetFlag",
                            "TreatmentGroup",
                            "GroupLabel",
                            "Segment",
                            "MonthlyRevenueUSD",
                            "InterventionCostUSD",
                            "ExpectedNetProfitUSD",
                        ]
                    ].head(100)
                    st.dataframe(
                        display_df.style.format(
                            {
                                "ChurnProbability": "{:.1%}",
                                "MonthlyRevenueUSD": "${:,.2f}",
                                "InterventionCostUSD": "${:,.2f}",
                                "ExpectedNetProfitUSD": "${:,.2f}",
                            }
                        ),
                        width="stretch",
                    )
        else:
            st.info("Click **Score Batch** to score 500 sample customers (or open **Data & Options** to upload your own CSV).")

    # ---------------- TAB 3: MONITORING & DRIFT (DETAILS COLLAPSED) ----------------
    with tab3:
        summary = store.get_metrics_summary(mode=active_mode)
        recent = store.get_recent_predictions(limit=500, mode=active_mode)
        drift = compute_drift_report(
            records=recent,
            reference_profile=mode_bundle["reference_profile"],
            min_samples=20,
            mode=active_mode,
        )

        status = drift["overall_status"]
        if status == "OK":
            st.success(f"Health Status: {status} ({drift['sample_count']} recent predictions checked)")
        elif status == "WARN":
            st.warning(f"Health Status: {status} — Moderate data shift detected ({drift['sample_count']} samples)")
        elif status == "ALERT":
            st.error(f"Health Status: {status} — Significant data shift detected ({drift['sample_count']} samples)")
        else:
            st.info(f"Health Status: {status} — {drift.get('message', '')}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Logged Scores", f"{summary['total_predictions']:,}", delta=f"Mode: {active_mode}")
        m2.metric("Flagged Share", f"{summary['flag_rate']:.1%}", delta=f"{summary['flagged_count']:,} flagged")
        m3.metric("Avg Churn Risk", f"{summary['avg_churn_prob']:.1%}", delta=f"Outcomes: {summary['outcomes_recorded']:,}")
        m4.metric("Speed (Avg / P95)", f"{summary['avg_latency_ms']:.1f} ms", delta=f"P95: {summary['p95_latency_ms']:.1f} ms")

        if drift["prediction_drift"] is not None:
            st.plotly_chart(build_score_shift_figure(drift["prediction_drift"]), width="stretch")

            with st.expander("View Feature Drift Tables (PSI & KS)", expanded=False):
                d1, d2 = st.columns(2)
                with d1:
                    st.markdown("**Numeric Feature Shift**")
                    num_df = pd.DataFrame(drift["numeric_drift"]).head(15)
                    if not num_df.empty and "feature" in num_df.columns:
                        num_df["feature"] = num_df["feature"].map(humanize_feature_name)
                    st.dataframe(num_df, width="stretch")
                with d2:
                    st.markdown("**Category Shift**")
                    cat_df = pd.DataFrame(drift["categorical_drift"]).head(15)
                    if not cat_df.empty and "feature" in cat_df.columns:
                        cat_df["feature"] = cat_df["feature"].map(humanize_feature_name)
                    st.dataframe(cat_df, width="stretch")

        if drift.get("delayed_outcomes"):
            out = drift["delayed_outcomes"]
            with st.expander("Realized Campaign Results (USD)", expanded=True):
                o1, o2, o3, o4 = st.columns(4)
                o1.metric("Actual Churn Rate", f"{out['realized_churn_rate']:.1%}")
                o2.metric("Precision / Recall", f"{out['precision']:.2f} / {out['recall']:.2f}")
                o3.metric("Offer Acceptance", f"{out['realized_acceptance_rate']:.1%}" if out["realized_acceptance_rate"] is not None else "N/A")
                o4.metric("Realized Net Profit", f"${out['realized_net_profit_usd']:,.2f}", delta=f"ROI: {out['realized_roi']:.2f}x")
                if out.get("ab_causal_uplift"):
                    ab = out["ab_causal_uplift"]
                    st.markdown("**A/B Holdout Causal Uplift**")
                    ab1, ab2, ab3, ab4 = st.columns(4)
                    ab1.metric("Treated Retention", f"{ab['treated_retention_rate']:.1%}", delta=f"n={ab['treated_count']:,}")
                    ab2.metric("Control Retention", f"{ab['control_retention_rate']:.1%}", delta=f"n={ab['control_count']:,}")
                    ab3.metric("Incremental Lift", f"{ab['incremental_retention_lift']:+.1%}")
                    ab4.metric("Incremental Saves", f"{ab['incremental_saves']:+.1f}")

        if PRO_VS_REA_FIG.exists():
            with st.expander("View Proactive vs. Reactive Holdout Chart", expanded=False):
                st.image(str(PRO_VS_REA_FIG), width="stretch")


if __name__ == "__main__":
    render_dashboard()
