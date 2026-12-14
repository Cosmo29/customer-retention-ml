"""Showcase UI for the Cell2Cell Customer Churn Prediction & Retention Service (USD).

Designed from scratch to demonstrate service functionality, model performance,
and business ROI clearly:
  1. Overview & Performance
  2. Try Single Prediction (/predict)
  3. Batch Campaign Scoring (/predict/batch)
  4. Service Health & Drift (/monitoring/drift)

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
    MIN_EXPECTED_ROI,
    PAID_OFFER_LOWER_PROB,
    PERSUADABLE_LOWER_PROB,
    PERSUADABLE_UPPER_PROB,
    RANDOM_STATE,
    RECOMMENDED_TOPK,
)
from backend.core.data_loader import prepare_inference_df
from backend.models.classifier import explain_single_prediction, warm_shap_explainers
from backend.monitoring.drift import compute_drift_report
from backend.utils.business_metrics import (
    calculate_customer_roi,
    classify_outreach_tier,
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
COLOR_SLATE = "#94A3B8"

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
    "equipment_to_tenure_ratio": "Phone Age / Tenure Ratio",
    "AgeHH1": "Customer Age",
    "AgeHH2": "Secondary Age",
    "CustomerCareCalls": "Support Calls / mo",
    "DroppedCalls": "Dropped Calls",
    "BlockedCalls": "Blocked Calls",
    "UnansweredCalls": "Unanswered Calls",
    "OutboundCalls": "Outbound Calls",
    "InboundCalls": "Inbound Calls",
    "ReceivedCalls": "Received Calls",
    "PeakCallsInOut": "Peak Calls",
    "OffPeakCallsInOut": "Off-Peak Calls",
    "DirectorAssistedCalls": "Directory Calls",
    "ThreewayCalls": "3-Way Calls",
    "CallForwardingCalls": "Call Forwarding",
    "CallWaitingCalls": "Call Waiting",
    "DroppedBlockedCalls": "Dropped & Blocked Calls",
    "drop_block_rate": "Call Failure Rate",
    "OverageMinutes": "Overage Minutes",
    "RoamingCalls": "Roaming Calls",
    "Handsets": "Total Phones Owned",
    "HandsetModels": "Phone Models Used",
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
    "IncomeGroup": "Income Tier",
    "PrizmCode": "Neighborhood Type",
    "Occupation": "Occupation",
    "MaritalStatus": "Marital Status",
    "AdjustmentsToCreditRating": "Credit Adjustments",
    "revenue_per_minute": "Cost per Minute ($)",
    "care_calls_per_month": "Support Calls / Month",
    "overage_ratio": "Overage Share",
    "recurring_vs_total_rev": "Billing Shock vs Base Plan ($)",
    "inbound_outbound_ratio": "Inbound / Outbound Call Ratio",
    "peak_offpeak_ratio": "Peak / Off-Peak Call Ratio",
    "calls_per_minute": "Calls per Minute",
    "revenue_vs_minutes_trend": "Bill vs Usage Trend (%)",
    "active_sub_ratio": "Active Line Share",
    "overage_to_recurring_ratio": "Overage vs Base Plan",
    "equipment_x_tenure_log": "Phone Age x Tenure Interaction",
    "trend_divergence_scaled": "Scaled Bill vs Usage Divergence",
    "minutes_per_recurring_dollar": "Minutes per $1 Base Plan",
    "handset_to_rev_ratio": "Phone Price / Monthly Bill Ratio",
    "care_per_drop_ratio": "Support Calls per Failed Call",
    "offpeak_call_share": "Off-Peak Share of Calls",
    "ServiceArea_target_enc": "Service Area Historical Risk",
}

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "At-Risk VIP (High Bill, Dropping Usage)": {
        "CustomerID": "VIP_104",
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
    "Loyal Customer (Long Tenure, New Phone)": {
        "CustomerID": "LOYAL_208",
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
    "High-Friction Watchlist (Many Support Calls)": {
        "CustomerID": "RISK_319",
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
}

UPLIFT_DISPLAY: dict[str, dict[str, str]] = {
    "PERSUADABLE": {
        "label": "Worth Saving (30%–75% Risk)",
        "pill_class": "pill-amber",
        "action": "Send Retention Offer",
        "summary": "Sweet spot where a targeted offer earns positive net profit.",
    },
    "SURE_THING": {
        "label": "Safe / Loyal (<30% Risk)",
        "pill_class": "pill-blue",
        "action": "No Discount Needed",
        "summary": "Likely to stay on their own. Save your discount budget.",
    },
    "LOST_CAUSE": {
        "label": "Extreme Risk (>75% Risk)",
        "pill_class": "pill-red",
        "action": "Escalate to Specialist",
        "summary": "Very high churn risk. Avoid wasting promo credits.",
    },
}


def format_usd(value: float, decimals: int = 0) -> str:
    """Format USD currency cleanly so negatives render as -$12.50 instead of $-12.50."""
    num = float(value)
    sign = "-" if num < 0 else ""
    return f"{sign}${abs(num):,.{decimals}f}"


@st.cache_resource
def load_model_bundle() -> dict[str, Any] | None:
    """Load the frozen dual-mode Cell2Cell model bundle from disk and warm fold-0 SHAP explainers."""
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
def load_sample_accounts(limit: int = 150) -> pd.DataFrame:
    """Load a representative sample of Cell2Cell customer rows."""
    data_path = ROOT_DIR / DATA_PATH
    if not data_path.exists():
        return pd.DataFrame(list(DEMO_PRESETS.values()))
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
    if clean.startswith("missingindicator_"):
        base_col = clean[len("missingindicator_") :]
        return f"Missing: {FRIENDLY_FEATURE_NAMES.get(base_col, base_col)}"
    if clean in FRIENDLY_FEATURE_NAMES:
        return FRIENDLY_FEATURE_NAMES[clean]
    if clean.endswith("_freq"):
        base_col = clean[: -len("_freq")]
        return f"{FRIENDLY_FEATURE_NAMES.get(base_col, base_col)} Frequency"
    if "_" in clean:
        base, val = clean.split("_", 1)
        if base in FRIENDLY_FEATURE_NAMES:
            suffix = "Frequency" if val == "freq" else val
            return f"{FRIENDLY_FEATURE_NAMES[base]}: {suffix}"
    return clean


def _coerce_float(value: Any, default: float = 0.0) -> float:
    parsed = pd.to_numeric(value, errors="coerce")
    return default if pd.isna(parsed) else float(parsed)


def _coerce_int(value: Any, default: int = 0) -> int:
    parsed = pd.to_numeric(value, errors="coerce")
    return default if pd.isna(parsed) else int(round(float(parsed)))


def inject_styles() -> None:
    """Apply clean single-canvas typography, spacing, and subtle card styling."""
    st.markdown(
        "\n".join(
            [
                "<style>",
                "@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');",
                "html, body, [class*='css'] { font-family: 'Fira Sans', system-ui, -apple-system, sans-serif; }",
                ".block-container { padding-top: 3.75rem; padding-bottom: 1.8rem; max-width: 1220px; }",
                "[data-testid='stHeader'] { background: rgba(255, 255, 255, 0.85); backdrop-filter: blur(6px); }",
                ".svc-title { font-size: 1.55rem; font-weight: 700; color: #0F172A; margin: 0; line-height: 1.2; }",
                ".svc-sub { font-size: 0.92rem; color: #475569; margin: 3px 0 0 0; }",
                ".result-card { background: #FFFFFF; border: 1px solid #DBEAFE; border-radius: 10px; padding: 14px 16px; margin-bottom: 10px; }",
                ".result-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 6px; }",
                ".mono-id { font-family: 'Fira Code', monospace; font-size: 0.95rem; font-weight: 600; color: #1E3A8A; }",
                ".pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }",
                ".pill-blue { background: #DBEAFE; color: #1E40AF; }",
                ".pill-amber { background: #FEF3C7; color: #92400E; }",
                ".pill-red { background: #FEE2E2; color: #991B1B; }",
                ".action-title { font-size: 1.05rem; font-weight: 700; color: #0F172A; margin: 2px 0; }",
                ".action-copy { font-size: 0.88rem; color: #475569; margin: 0; }",
                "</style>",
            ]
        ),
        unsafe_allow_html=True,
    )


def build_strategy_comparison_figure(pers_summary: list[dict[str, Any]]) -> go.Figure:
    """Plot spend vs net profit across targeting strategies from holdout evaluation."""
    label_map = {
        "Persuadables (+EV in band)": "Worth-Saving (30%–75%)",
        "Top-30% (Ranked)": "Top 30% Risk",
        "Blanket Treat-All (100%)": "Offer Everyone",
    }
    rows = [r for r in pers_summary if r.get("strategy") in label_map]
    labels = [label_map[r["strategy"]] for r in rows]
    spends = [float(r["total_investment_usd"]) for r in rows]
    profits = [float(r["expected_net_profit_usd"]) for r in rows]
    rois = [float(r["roi"]) for r in rows]
    targets = [int(r["customers_targeted"]) for r in rows]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Promo Spend",
                x=labels,
                y=spends,
                marker_color=COLOR_SLATE,
                text=[f"${v / 1000:.1f}K" for v in spends],
                textposition="outside",
                customdata=list(zip(targets, rois)),
                hovertemplate="<b>%{x}</b><br>Spend: $%{y:,.0f}<br>Targeted: %{customdata[0]:,}<extra></extra>",
            ),
            go.Bar(
                name="Expected Net Profit",
                x=labels,
                y=profits,
                marker_color=COLOR_PRIMARY,
                text=[f"${v / 1000:.1f}K" for v in profits],
                textposition="outside",
                customdata=list(zip(targets, rois)),
                hovertemplate="<b>%{x}</b><br>Net Profit: $%{y:,.0f}<br>ROI: %{customdata[1]:.2f}x<extra></extra>",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Holdout Business Impact: Targeted vs. Offering Everyone",
        yaxis_title="USD ($)",
        height=330,
        margin=dict(l=15, r=15, t=44, b=58),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


def build_global_drivers_figure(shap_top_features: list[dict[str, Any]], top_n: int = 8) -> go.Figure:
    """Plot top distinct global SHAP churn drivers in plain English."""
    seen: set[str] = set()
    filtered: list[dict[str, Any]] = []
    for item in shap_top_features:
        feat = str(item.get("feature", ""))
        canonical = "CurrentEquipmentDays" if feat == "equipment_age_years" else feat
        if canonical in seen:
            continue
        seen.add(canonical)
        filtered.append(item)
        if len(filtered) >= top_n:
            break

    rows = list(reversed(filtered))
    names = [humanize_feature_name(r["feature"]) for r in rows]
    vals = [float(r["mean_abs_shap"]) for r in rows]
    max_val = max(vals) if vals else 0.1
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=COLOR_PRIMARY,
            text=[f"{v:.3f}" for v in vals],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Avg Importance: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Top Signals Driving Churn Predictions Overall",
        xaxis_title="Average Impact Strength",
        yaxis_title="",
        height=330,
        margin=dict(l=10, r=50, t=44, b=58),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(showgrid=True, gridcolor="#F1F5F9", range=[0, max_val * 1.22]),
    )
    return fig


def build_mode_comparison_figure(bundle: dict[str, Any]) -> go.Figure:
    """Plot interactive Proactive vs Reactive net profit across targeting strategies."""
    strategies = [
        ("Persuadables (+EV in band)", "Worth-Saving (30%–75%)"),
        ("Top-30% (Ranked)", "Top 30% Risk"),
        ("Blanket Treat-All (100%)", "Offer Everyone"),
    ]
    x_labels = [label for _, label in strategies]
    bars = []
    for mode_key, mode_title, bar_color in (
        ("proactive", "Proactive Outbound ($2, 25% save)", COLOR_SLATE),
        ("reactive", "Reactive Save Desk ($5, 35% save)", COLOR_PRIMARY),
    ):
        mb = get_active_mode_bundle(bundle, mode_key)
        summary_map = {r["strategy"]: r for r in mb.get("persuadables_test_summary", [])}
        profits = [float(summary_map.get(key, {}).get("expected_net_profit_usd", 0.0)) for key, _ in strategies]
        rois = [float(summary_map.get(key, {}).get("roi", 0.0)) for key, _ in strategies]
        bars.append(
            go.Bar(
                name=mode_title,
                x=x_labels,
                y=profits,
                marker_color=bar_color,
                text=[f"${v / 1000:.1f}K" for v in profits],
                textposition="outside",
                customdata=rois,
                hovertemplate="<b>%{x}</b><br>Net Profit: $%{y:,.0f}<br>ROI: %{customdata:.2f}x<extra></extra>",
            )
        )

    fig = go.Figure(data=bars)
    fig.update_layout(
        barmode="group",
        title="Proactive vs. Reactive Holdout Net Profit (USD)",
        yaxis_title="Expected Net Profit ($)",
        height=310,
        margin=dict(l=15, r=15, t=44, b=58),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


def build_risk_gauge_figure(churn_prob: float) -> go.Figure:
    """Create a compact churn probability gauge with 30%-75% target zone."""
    pct = float(churn_prob) * 100.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 32, "color": "#0F172A"}},
            title={"text": "Churn Risk (Target Zone: 30%–75%)", "font": {"size": 12, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B", "tickfont": {"size": 11}},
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
    fig.update_layout(height=215, margin=dict(l=28, r=34, t=40, b=8))
    return fig


def build_shap_figure(drivers: list[dict[str, Any]]) -> go.Figure:
    """Plot local Top-5 SHAP drivers for a single customer prediction."""
    ordered = list(reversed(drivers))
    features = [humanize_feature_name(item["feature"]) for item in ordered]
    values = [float(item["shap_value"]) for item in ordered]
    colors = [COLOR_ORANGE if v > 0 else COLOR_PRIMARY for v in values]
    directions = ["Increases churn risk" if v > 0 else "Lowers churn risk" for v in values]

    min_x = min(values + [0.0])
    max_x = max(values + [0.0])
    span = max(max_x - min_x, 0.08)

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
        title=dict(text="Why This Score? (Orange = Higher Risk, Blue = Lower)", font=dict(size=14)),
        xaxis_title="Impact on Churn Risk",
        yaxis_title="",
        height=275,
        margin=dict(l=14, r=42, t=40, b=30),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
            range=[min_x - 0.34 * span, max_x + 0.28 * span],
        ),
        yaxis=dict(showgrid=False),
    )
    return fig


def build_score_shift_figure(pred_drift: dict[str, Any]) -> go.Figure:
    """Compare training baseline vs live prediction score distribution."""
    edges = pred_drift["bin_edges"]
    labels = [f"{edges[i]:.0%}-{edges[i + 1]:.0%}" for i in range(len(edges) - 1)]
    ref_pct = [p * 100.0 for p in pred_drift["reference_bin_proportions"]]
    curr_pct = [p * 100.0 for p in pred_drift["current_bin_proportions"]]

    fig = go.Figure(
        data=[
            go.Bar(name="Training Baseline", x=labels, y=ref_pct, marker_color=COLOR_SLATE),
            go.Bar(name="Recent Live Scores", x=labels, y=curr_pct, marker_color=COLOR_PRIMARY),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Live Churn Risk Scores vs. Training Baseline",
        xaxis_title="Churn Risk Band",
        yaxis_title="Share of Customers (%)",
        height=300,
        margin=dict(l=20, r=20, t=42, b=34),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
    )
    return fig


def build_batch_quadrant_figure(scored_df: pd.DataFrame) -> go.Figure:
    """Plot customer counts across Safe / Worth Saving / Extreme Risk groups."""
    counts = [
        ("Safe / Loyal (<30%)", int((scored_df["UpliftSegment"] == "SURE_THING").sum()), COLOR_PRIMARY),
        ("Worth Saving (30%–75%)", int((scored_df["UpliftSegment"] == "PERSUADABLE").sum()), COLOR_AMBER),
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
        title="Customer Risk Groups in Batch",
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
    """Compare selected targeting policy against offering everyone a discount."""
    categories = ["Promo Spend", "Expected Net Profit"]
    fig = go.Figure(
        data=[
            go.Bar(
                name="Offer Everyone",
                x=categories,
                y=[blanket_spend, blanket_profit],
                marker_color=COLOR_SLATE,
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
        title="Money Saved & Profit vs. Discounting Everyone",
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
    """Score one customer row, compute SHAP drivers, and resolve USD retention strategy."""
    t0 = time.perf_counter()
    X_inf = prepare_inference_df([payload], mode_bundle["feature_columns"])
    X_proc = mode_bundle["preprocessor"].transform(X_inf)
    churn_prob = float(mode_bundle["model"].predict_proba(X_proc)[0, 1])
    drivers = explain_single_prediction(mode_bundle, X_inf, top_n=5)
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


def render_dashboard() -> None:
    """Render the 4-tab showcase UI for the Cell2Cell churn prediction service."""
    st.set_page_config(
        page_title="Cell2Cell Churn Prediction Service",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_styles()

    bundle = load_model_bundle()
    if not bundle:
        st.error("No trained model found at `artifacts/churn_model.joblib`. Run `scripts/train.py` first.")
        st.stop()

    store = get_prediction_store()
    sample_df = load_sample_accounts(limit=150)

    # ---------------- CLEAN TOP HEADER + MODE SELECTOR ----------------
    hdr_left, hdr_right = st.columns([2.6, 1.3])
    with hdr_left:
        st.markdown(
            "\n".join(
                [
                    '<div class="svc-title">Customer Churn Prediction Service</div>',
                    '<p class="svc-sub">Predicts churn risk (%), explains top reasons, and targets only customers worth saving.</p>',
                ]
            ),
            unsafe_allow_html=True,
        )
    with hdr_right:
        mode_choice = st.selectbox(
            "Service Mode",
            options=["Proactive Outbound ($2 cost, 25% save)", "Reactive Save Desk ($5 cost, 35% save)"],
            index=0,
            help=(
                "Proactive scores customers before they call (no retention-call leakage). "
                "Reactive runs when a customer contacts the save desk."
            ),
        )

    active_mode = "reactive" if mode_choice.startswith("Reactive") else "proactive"
    mode_bundle = get_active_mode_bundle(bundle, active_mode)
    contact_cost_usd = float(mode_bundle.get("contact_cost_usd", 2.0))
    success_rate = float(mode_bundle.get("success_rate", 0.25))
    recommended_cutoff = resolve_recommended_cutoff(mode_bundle)

    test_metrics = mode_bundle["test_metrics"]
    topk_30 = next(
        (r for r in mode_bundle.get("topk_test_summary", []) if abs(float(r.get("k_fraction", 0)) - 0.30) < 1e-6),
        None,
    )
    pers_ev = next(
        (r for r in mode_bundle.get("persuadables_test_summary", []) if r.get("strategy") == "Persuadables (+EV in band)"),
        None,
    )

    tab_overview, tab_single, tab_batch, tab_monitor = st.tabs(
        [
            "1. Overview & Performance",
            "2. Try Single Prediction",
            "3. Batch Campaign Scoring",
            "4. Health & Drift Monitor",
        ]
    )

    # ---------------- TAB 1: OVERVIEW & PERFORMANCE ----------------
    with tab_overview:
        k1, k2, k3, k4 = st.columns(4)
        if pers_ev:
            k1.metric("Net Profit (Target Band)", format_usd(pers_ev["expected_net_profit_usd"]), delta=f"{pers_ev['roi']:.2f}x ROI")
            k2.metric("Promo Spend Saved", format_usd(pers_ev["spend_saved_vs_blanket_usd"]), delta="vs. offering everyone", delta_color="off")
        k3.metric("Top-30% Churn Lift", f"{topk_30['lift_vs_random']:.2f}x" if topk_30 else "N/A", delta="vs. random guessing", delta_color="off")
        k4.metric("Model Ranking (AUC)", f"{test_metrics['roc_auc']:.3f}", delta=f"PR-AUC: {test_metrics['pr_auc']:.3f}", delta_color="off")

        c_left, c_right = st.columns([1.15, 1.0], gap="large")
        with c_left:
            pers_rows = mode_bundle.get("persuadables_test_summary", [])
            if pers_rows:
                st.plotly_chart(build_strategy_comparison_figure(pers_rows), width="stretch")
        with c_right:
            shap_top = mode_bundle.get("shap_top_features", [])
            if shap_top:
                st.plotly_chart(build_global_drivers_figure(shap_top, top_n=8), width="stretch")

        with st.expander("How the Service Works & Technical Benchmarks", expanded=False):
            st.markdown(
                "- **1. Predict:** Calibrated gradient boosting estimates churn risk (`0%–100%`) from billing, usage, phone age, and support calls.\n"
                "- **2. Group:** `Safe (<30%)` keeps standard care, `Worth Saving (30%–75%)` gets a targeted offer, and `Extreme Risk (>75%)` goes to specialist review.\n"
                "- **3. Explain & Monitor:** Returns the top 5 risk drivers per prediction and tracks live score shifts."
            )
            tech_rows = []
            for m_name in ("proactive", "reactive"):
                mb = get_active_mode_bundle(bundle, m_name)
                tm = mb["test_metrics"]
                pe = next((r for r in mb.get("persuadables_test_summary", []) if r.get("strategy") == "Persuadables (+EV in band)"), {})
                tech_rows.append(
                    {
                        "Mode": m_name.title(),
                        "Features": int(mb.get("n_transformed_features", 0)),
                        "ROC-AUC": round(float(tm["roc_auc"]), 4),
                        "PR-AUC": round(float(tm["pr_auc"]), 4),
                        "Brier Score": round(float(tm["brier_score"]), 4),
                        "Contact Cost ($)": float(mb.get("contact_cost_usd", 2.0)),
                        "Save Rate": f"{float(mb.get('success_rate', 0.25)):.0%}",
                        "Target Band Profit ($)": round(float(pe.get("expected_net_profit_usd", 0.0)), 0),
                    }
                )
            tech_df = pd.DataFrame(tech_rows)
            st.dataframe(
                tech_df.style.format(
                    {
                        "ROC-AUC": "{:.4f}",
                        "PR-AUC": "{:.4f}",
                        "Brier Score": "{:.4f}",
                        "Contact Cost ($)": "${:,.2f}",
                        "Target Band Profit ($)": "${:,.0f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
            if isinstance(bundle.get("modes"), dict) and len(bundle["modes"]) >= 2:
                st.divider()
                st.plotly_chart(build_mode_comparison_figure(bundle), width="stretch")

    # ---------------- TAB 2: TRY SINGLE PREDICTION (/predict) ----------------
    with tab_single:
        in_col, out_col = st.columns([1.0, 1.25], gap="large")

        with in_col:
            src_mode = st.radio(
                "Choose Input Source",
                options=["Demo Presets", "Real Sample Account"],
                horizontal=True,
            )
            if src_mode == "Demo Presets":
                preset_name = st.selectbox("Select Preset", list(DEMO_PRESETS.keys()), index=0)
                base_row = dict(DEMO_PRESETS[preset_name])
                actual_label = None
            else:
                labels = [
                    f"{r['CustomerID']} (${_coerce_float(r.get('MonthlyRevenue')):,.0f}/mo, {_coerce_int(r.get('MonthsInService'))} mos)"
                    for _, r in sample_df.iterrows()
                ]
                chosen_idx = st.selectbox("Select Account", list(range(len(labels))), format_func=lambda i: labels[i])
                raw = sample_df.iloc[int(chosen_idx)].to_dict()
                actual_label = str(raw.get("Churn")) if pd.notna(raw.get("Churn")) else None
                base_row = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in raw.items() if k != "Churn"}

            with st.form("single_predict_form"):
                f1, f2 = st.columns(2)
                with f1:
                    in_rev = st.number_input("Monthly Bill ($)", min_value=-20.0, max_value=2000.0, value=_coerce_float(base_row.get("MonthlyRevenue"), 62.5), step=2.5)
                    in_equip = st.number_input("Phone Age (Days)", min_value=0, max_value=3000, value=max(0, _coerce_int(base_row.get("CurrentEquipmentDays"), 480)), step=15)
                    in_pct_min = st.number_input("Usage Change (%)", min_value=-5000.0, max_value=5000.0, value=_coerce_float(base_row.get("PercChangeMinutes"), 0.0), step=10.0)
                with f2:
                    in_tenure = st.number_input("Tenure (Months)", min_value=1, max_value=120, value=max(1, _coerce_int(base_row.get("MonthsInService"), 16)), step=1)
                    in_mins = st.number_input("Monthly Minutes", min_value=0.0, max_value=10000.0, value=_coerce_float(base_row.get("MonthlyMinutes"), 380.0), step=20.0)
                    in_care = st.number_input("Support Calls / mo", min_value=0.0, max_value=400.0, value=max(0.0, _coerce_float(base_row.get("CustomerCareCalls"), 1.0)), step=0.5)

                in_ret_calls = _coerce_int(base_row.get("RetentionCalls"), 0)
                in_made_ret = str(base_row.get("MadeCallToRetentionTeam") or "No")
                if active_mode == "reactive":
                    r1, r2 = st.columns(2)
                    in_made_ret = r1.selectbox("Called Save Desk?", ["No", "Yes"], index=1 if in_made_ret == "Yes" else 0)
                    in_ret_calls = int(r2.number_input("Past Save-Desk Calls", min_value=0, max_value=20, value=max(0, in_ret_calls), step=1))

                with st.expander("More Account Fields (Optional)", expanded=False):
                    m1, m2 = st.columns(2)
                    in_rec = m1.number_input("Base Plan Charge ($)", min_value=-20.0, max_value=1000.0, value=_coerce_float(base_row.get("TotalRecurringCharge"), 55.0), step=2.5)
                    in_drops = m1.number_input(
                        "Dropped + Blocked Calls",
                        min_value=0.0,
                        max_value=700.0,
                        value=max(0.0, _coerce_float(base_row.get("DroppedCalls"), 1.0) + _coerce_float(base_row.get("BlockedCalls"), 0.0)),
                        step=0.5,
                    )
                    handset_opts = ["Unknown", "10", "30", "60", "80", "100", "130", "150", "200", "250", "300", "400"]
                    curr_hp = str(base_row.get("HandsetPrice") or "Unknown")
                    if curr_hp.endswith(".0"):
                        curr_hp = curr_hp[:-2]
                    in_hp = m2.selectbox("Phone Price ($)", handset_opts, index=handset_opts.index(curr_hp) if curr_hp in handset_opts else 0)
                    credit_opts = ["1-Highest", "2-High", "3-Good", "4-Medium", "5-Low", "6-VeryLow", "7-Lowest"]
                    curr_cr = str(base_row.get("CreditRating") or "3-Good")
                    in_cr = m2.selectbox("Credit Tier", credit_opts, index=credit_opts.index(curr_cr) if curr_cr in credit_opts else 2)

                run_predict = st.form_submit_button("Predict Churn Risk", type="primary", width="stretch")

            orig_drops = _coerce_float(base_row.get("DroppedCalls"), 0.0) + _coerce_float(base_row.get("BlockedCalls"), 0.0)
            payload = {
                **base_row,
                "MonthlyRevenue": float(in_rev),
                "TotalRecurringCharge": float(in_rec),
                "MonthlyMinutes": float(in_mins),
                "PercChangeMinutes": float(in_pct_min),
                "MonthsInService": float(in_tenure),
                "CurrentEquipmentDays": float(in_equip),
                "CustomerCareCalls": float(in_care),
                "HandsetPrice": in_hp,
                "CreditRating": in_cr,
                "MadeCallToRetentionTeam": in_made_ret,
                "RetentionCalls": int(in_ret_calls),
            }
            if abs(float(in_drops) - orig_drops) > 1e-6:
                payload["DroppedCalls"] = float(in_drops)
                payload["BlockedCalls"] = 0.0
                payload["DroppedBlockedCalls"] = float(in_drops)

        baseline_scored = score_single_customer(
            payload=base_row,
            mode_bundle=mode_bundle,
            active_mode=active_mode,
            recommended_cutoff=recommended_cutoff,
            contact_cost_usd=contact_cost_usd,
            success_rate=success_rate,
        )
        scored = score_single_customer(
            payload=payload,
            mode_bundle=mode_bundle,
            active_mode=active_mode,
            recommended_cutoff=recommended_cutoff,
            contact_cost_usd=contact_cost_usd,
            success_rate=success_rate,
        )
        prob_delta_pct = (scored["churn_prob"] - baseline_scored["churn_prob"]) * 100.0
        strategy = scored["strategy"]
        uplift_meta = UPLIFT_DISPLAY.get(strategy["uplift_segment"], UPLIFT_DISPLAY["PERSUADABLE"])

        if run_predict:
            pid = store.log_prediction(
                customer_id=str(payload.get("CustomerID", "DEMO_USER")),
                payload=scored["logged_payload"],
                churn_prob=scored["churn_prob"],
                will_churn=scored["will_churn"],
                risk_level=strategy["risk_level"],
                recommended_cutoff=recommended_cutoff,
                ltv_usd=strategy["ltv_usd"],
                intervention_cost_usd=strategy["retention_cost_usd"],
                expected_roi=strategy["expected_roi"],
                latency_ms=scored["latency_ms"],
                mode=active_mode,
                uplift_segment=strategy["uplift_segment"],
                model_version=MODEL_VERSION,
            )
            st.session_state["last_single_pid"] = pid

        with out_col:
            cust_id_esc = html.escape(str(payload.get("CustomerID", "DEMO")))
            actual_tag = ""
            if actual_label in {"Yes", "No"}:
                actual_tag = f' <span class="pill pill-blue" style="background:#E2E8F0;color:#334155;">Actual: {"Churned" if actual_label == "Yes" else "Stayed"}</span>'

            next_steps = "; ".join(strategy["recommended_actions"][:2])
            st.markdown(
                "\n".join(
                    [
                        '<div class="result-card">',
                        '<div class="result-head">',
                        f'<div><span class="mono-id">Account {cust_id_esc}</span> <span class="pill pill-blue" style="background:#E2E8F0;color:#334155;margin-left:6px;">{html.escape(strategy["segment"])}</span>{actual_tag}</div>',
                        f'<div><span class="pill {uplift_meta["pill_class"]}">{html.escape(uplift_meta["label"])}</span></div>',
                        "</div>",
                        f'<div class="action-title">Action: {html.escape(uplift_meta["action"])}</div>',
                        f'<p class="action-copy">{html.escape(uplift_meta["summary"])}</p>',
                        f'<p class="action-copy" style="margin-top:6px;color:#1E3A8A;"><strong>Next steps:</strong> {html.escape(next_steps)}</p>',
                        "</div>",
                    ]
                ),
                unsafe_allow_html=True,
            )

            g_col, m_col = st.columns([1.05, 1.0])
            with g_col:
                st.plotly_chart(build_risk_gauge_figure(scored["churn_prob"]), width="stretch")
                if abs(prob_delta_pct) >= 0.05:
                    st.caption(f"Change vs. baseline: `{prob_delta_pct:+.1f}%` (was `{baseline_scored['churn_prob']:.1%}`)")
                else:
                    st.caption("Showing unedited baseline score.")
            with m_col:
                st.metric("12-Month Margin Value", format_usd(strategy["ltv_usd"]))
                tier_labels = {
                    "PAID_RETENTION_OFFER": "Paid Retention Offer",
                    "LOW_COST_CHECKIN": "Low-Cost Check-In ($0.25)",
                    "NO_OFFER": "No Offer",
                    "ESCALATED_REVIEW": "Specialist Review",
                }
                tier_text = tier_labels.get(strategy["outreach_tier"], strategy["outreach_tier"])
                if strategy["outreach_tier"] == "PAID_RETENTION_OFFER":
                    st.metric("Offer + Contact Cost", format_usd(strategy["retention_cost_usd"], 2))
                    st.metric("Expected Net Profit", format_usd(strategy["prob_weighted_net_profit_usd"], 2), delta=f"{strategy['prob_weighted_roi']:.2f}x Prob-Weighted ROI")
                elif strategy["outreach_tier"] == "LOW_COST_CHECKIN":
                    st.metric("Automated Check-In Cost", format_usd(strategy["checkin_cost_usd"], 2), delta="No paid promo credit", delta_color="off")
                    st.metric("Paid Offer (If Sent)", format_usd(strategy["prob_weighted_net_profit_usd"], 2), delta="Below ROI / 40% gate", delta_color="off")
                else:
                    st.metric("Offer Cost (If Sent)", format_usd(strategy["retention_cost_usd"], 2), delta="Skipped ($0 spent)", delta_color="off")
                    st.metric("Net Profit (If Offered)", format_usd(strategy["expected_net_profit_usd"], 2), delta="Hold offer, save budget", delta_color="off")
                st.caption(f"Outreach Tier: **{tier_text}**")

            st.plotly_chart(build_shap_figure(scored["drivers"]), width="stretch")

            with st.expander("View API Payload & JSON Response (/predict)", expanded=False):
                api_req = {
                    "CustomerID": str(payload.get("CustomerID", "API_USER")),
                    "mode": active_mode,
                    "MonthlyRevenue": float(payload["MonthlyRevenue"]),
                    "MonthlyMinutes": float(payload["MonthlyMinutes"]),
                    "TotalRecurringCharge": float(payload["TotalRecurringCharge"]),
                    "CustomerCareCalls": float(payload["CustomerCareCalls"]),
                    "MonthsInService": float(payload["MonthsInService"]),
                    "CurrentEquipmentDays": float(payload["CurrentEquipmentDays"]),
                    "PercChangeMinutes": float(payload["PercChangeMinutes"]),
                }
                api_res = {
                    "customer_id": api_req["CustomerID"],
                    "mode": active_mode,
                    "currency": "USD",
                    "churn_probability": round(scored["churn_prob"], 4),
                    "will_churn": scored["will_churn"],
                    "uplift_segment": strategy["uplift_segment"],
                    "segment": strategy["segment"],
                    "ltv_usd": round(strategy["ltv_usd"], 2),
                    "intervention_cost_usd": round(strategy["retention_cost_usd"], 2),
                    "expected_net_profit_usd": round(strategy["expected_net_profit_usd"], 2),
                    "expected_roi": round(strategy["expected_roi"], 2),
                    "recommended_actions": strategy["recommended_actions"],
                    "latency_ms": round(scored["latency_ms"], 2),
                }
                j1, j2 = st.columns(2)
                j1.caption("POST /predict (Request)")
                j1.json(api_req)
                j2.caption("Response (200 OK)")
                j2.json(api_res)

            with st.expander("Record Real-World Outcome (Updates Monitor)", expanded=False):
                with st.form("record_outcome_form"):
                    oc1, oc2, oc3 = st.columns(3)
                    actual_churn = oc1.selectbox("Outcome", [0, 1], format_func=lambda x: "Churned" if x == 1 else "Retained")
                    offer_sent = oc2.checkbox("Offer Sent?", value=scored["will_churn"])
                    offer_accepted = oc3.checkbox("Accepted?", value=False)
                    if st.form_submit_button("Save Outcome", width="stretch"):
                        pid = st.session_state.get("last_single_pid") or store.log_prediction(
                            customer_id=str(payload.get("CustomerID", "DEMO_USER")),
                            payload=scored["logged_payload"],
                            churn_prob=scored["churn_prob"],
                            will_churn=scored["will_churn"],
                            risk_level=strategy["risk_level"],
                            recommended_cutoff=recommended_cutoff,
                            ltv_usd=strategy["ltv_usd"],
                            intervention_cost_usd=strategy["retention_cost_usd"],
                            expected_roi=strategy["expected_roi"],
                            latency_ms=scored["latency_ms"],
                            mode=active_mode,
                            uplift_segment=strategy["uplift_segment"],
                            model_version=MODEL_VERSION,
                        )
                        if store.record_outcome(prediction_id=pid, actual_churn=actual_churn, offer_sent=offer_sent, offer_accepted=offer_accepted):
                            st.success(f"Saved outcome for prediction #{pid}.")

    # ---------------- TAB 3: BATCH CAMPAIGN SCORING (/predict/batch) ----------------
    with tab_batch:
        b_pol, b_opt, b_run = st.columns([1.6, 1.2, 0.9])
        targeting_choice = b_pol.selectbox(
            "Targeting Policy",
            options=["Worth-Saving Band (30%–75% Risk, Positive Profit)", "Highest-Risk Top %"],
            index=0,
        )
        top_k_pct = 30
        if targeting_choice == "Highest-Risk Top %":
            top_k_pct = st.slider("Target Highest-Risk Top %", min_value=5, max_value=100, value=30, step=5)

        with b_opt:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            with st.popover("Data & Options", width="stretch"):
                if st.button("Load 500-Customer Sample", width="stretch"):
                    data_path = ROOT_DIR / DATA_PATH
                    if data_path.exists():
                        st.session_state["batch_df"] = pd.read_csv(data_path).sample(n=500, random_state=RANDOM_STATE).reset_index(drop=True)
                    else:
                        st.error(f"Dataset not found at {data_path}")
                uploaded_file = st.file_uploader("Upload Custom CSV", type=["csv"])
                if uploaded_file is not None:
                    st.session_state["batch_df"] = pd.read_csv(uploaded_file)
                max_contacts = int(
                    st.number_input(
                        "Max Contacts Budget Cap (0 = no cap)",
                        min_value=0,
                        max_value=5000,
                        value=0,
                        step=25,
                    )
                )
                min_roi_filter = float(
                    st.number_input(
                        "Min Expected ROI for Paid Offer",
                        min_value=0.0,
                        max_value=3.0,
                        value=float(MIN_EXPECTED_ROI),
                        step=0.25,
                    )
                )
                log_to_store = st.checkbox("Log batch to Health Monitor", value=False)

        with b_run:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            run_batch = st.button("Run Batch Prediction", type="primary", width="stretch")

        if run_batch:
            batch_df: pd.DataFrame | None = st.session_state.get("batch_df")
            if batch_df is None or batch_df.empty:
                data_path = ROOT_DIR / DATA_PATH
                if data_path.exists():
                    batch_df = pd.read_csv(data_path).sample(n=500, random_state=RANDOM_STATE).reset_index(drop=True)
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
                for idx in range(n_rows):
                    raw_row = batch_df.iloc[idx].to_dict()
                    rev = float(pd.to_numeric(raw_row.get("MonthlyRevenue"), errors="coerce") or 0.0)
                    tenure = pd.to_numeric(raw_row.get("MonthsInService"), errors="coerce")
                    roi_list.append(
                        calculate_customer_roi(
                            monthly_revenue=rev,
                            tenure=None if pd.isna(tenure) else float(tenure),
                            contact_cost=contact_cost_usd,
                            success_rate=success_rate,
                        )
                    )

                outreach_tiers = []
                for i in range(n_rows):
                    net_i = (float(probs[i]) * success_rate * roi_list[i]["ltv_usd"]) - roi_list[i]["retention_cost_usd"]
                    roi_i = net_i / roi_list[i]["retention_cost_usd"] if roi_list[i]["retention_cost_usd"] > 0 else 0.0
                    outreach_tiers.append(classify_outreach_tier(float(probs[i]), roi_i, min_roi=min_roi_filter))

                if targeting_choice.startswith("Worth-Saving"):
                    target_flags = np.array(
                        [
                            outreach_tiers[i] == "PAID_RETENTION_OFFER"
                            and ((float(probs[i]) * success_rate * roi_list[i]["ltv_usd"]) - roi_list[i]["retention_cost_usd"] > 0.0)
                            for i in range(n_rows)
                        ],
                        dtype=bool,
                    )
                    cutoff_prob = float(PAID_OFFER_LOWER_PROB)
                else:
                    n_target = min(n_rows, max(1, int(round((top_k_pct / 100.0) * n_rows))))
                    target_flags = np.zeros(n_rows, dtype=bool)
                    target_flags[order[:n_target]] = True
                    cutoff_prob = float(probs[order[n_target - 1]])

                if max_contacts > 0 and int(target_flags.sum()) > max_contacts:
                    ranked_qualifying = [int(i) for i in order if target_flags[i]]
                    capped = set(ranked_qualifying[:max_contacts])
                    target_flags = np.array([i in capped for i in range(n_rows)], dtype=bool)
                    if ranked_qualifying[:max_contacts]:
                        cutoff_prob = float(probs[ranked_qualifying[max_contacts - 1]])

                rows_out = []
                store_batch = []
                blanket_inv = 0.0
                blanket_saved = 0.0
                for idx in range(n_rows):
                    raw_row = batch_df.iloc[idx].to_dict()
                    roi_info = roi_list[idx]
                    prob = float(probs[idx])
                    targeted = bool(target_flags[idx])
                    uplift_seg = classify_uplift_quadrant(prob)
                    outreach_tier = outreach_tiers[idx]
                    expected_saved = prob * roi_info["ltv_usd"] * success_rate
                    risk_level = (
                        "HIGH" if prob >= PERSUADABLE_UPPER_PROB else ("MEDIUM" if prob >= PERSUADABLE_LOWER_PROB else "LOW")
                    )
                    cust_id = str(raw_row.get("CustomerID", f"ROW_{idx}"))
                    blanket_inv += roi_info["retention_cost_usd"]
                    blanket_saved += expected_saved

                    rows_out.append(
                        {
                            "CustomerID": cust_id,
                            "ChurnProbability": prob,
                            "TargetFlag": targeted,
                            "OutreachTier": outreach_tier,
                            "UpliftSegment": uplift_seg,
                            "GroupLabel": UPLIFT_DISPLAY[uplift_seg]["label"],
                            "Segment": roi_info["segment"],
                            "MonthlyRevenueUSD": float(pd.to_numeric(raw_row.get("MonthlyRevenue"), errors="coerce") or 0.0),
                            "InterventionCostUSD": roi_info["retention_cost_usd"],
                            "ExpectedGrossSavedUSD": expected_saved,
                            "ExpectedNetProfitUSD": expected_saved - roi_info["retention_cost_usd"],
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
                                "recommended_cutoff": cutoff_prob,
                                "ltv_usd": roi_info["ltv_usd"],
                                "intervention_cost_usd": roi_info["retention_cost_usd"],
                                "expected_roi": roi_info["roi"],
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
            c1.metric("Customers to Contact", f"{bsum['targeted_count']:,} / {len(scored_df):,}", delta=f"Cutoff: {bsum['cutoff_prob']:.0%}", delta_color="off")
            c2.metric("Promo Budget", format_usd(bsum["tot_inv"]), delta=f"Saved: {format_usd(bsum['spend_saved_vs_blanket'])}")
            c3.metric("Expected Net Profit", format_usd(bsum["tot_net"]), delta=f"{bsum['tot_roi']:.2f}x ROI")
            c4.metric("Batch Speed", f"{bsum['total_ms']:.0f} ms", delta=f"{len(scored_df):,} rows", delta_color="off")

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

            campaign_csv = scored_df[scored_df["TargetFlag"]].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Target List (CSV)",
                data=campaign_csv,
                file_name=f"cell2cell_{active_mode}_campaign.csv",
                mime="text/csv",
            )
            with st.expander("View Scored Customer Table (Top 100)", expanded=False):
                table_filter = st.radio(
                    "Show Rows",
                    options=["Targeted Only", "All Scored"],
                    horizontal=True,
                )
                filtered_tbl = scored_df[scored_df["TargetFlag"]] if table_filter == "Targeted Only" else scored_df
                display_df = filtered_tbl[
                    [
                        "CustomerID",
                        "ChurnProbability",
                        "TargetFlag",
                        "OutreachTier",
                        "GroupLabel",
                        "Segment",
                        "MonthlyRevenueUSD",
                        "InterventionCostUSD",
                        "ExpectedNetProfitUSD",
                    ]
                ].head(100).rename(
                    columns={
                        "CustomerID": "Customer ID",
                        "ChurnProbability": "Churn Risk",
                        "TargetFlag": "Send Offer?",
                        "OutreachTier": "Outreach Tier",
                        "GroupLabel": "Group",
                        "Segment": "Value Tier",
                        "MonthlyRevenueUSD": "Monthly Bill",
                        "InterventionCostUSD": "Offer Cost",
                        "ExpectedNetProfitUSD": "Net Profit",
                    }
                )
                st.dataframe(
                    display_df.style.format(
                        {
                            "Churn Risk": "{:.1%}",
                            "Monthly Bill": "${:,.2f}",
                            "Offer Cost": "${:,.2f}",
                            "Net Profit": "${:,.2f}",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.info("Click **Run Batch Prediction** to score 500 sample customers (or open **Data & Options** to upload a CSV).")

    # ---------------- TAB 4: SERVICE HEALTH & DRIFT (/monitoring/drift) ----------------
    with tab_monitor:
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
            st.success(f"Health Status: OK ({drift['sample_count']} recent predictions checked)")
        elif status == "WARN":
            st.warning(f"Health Status: Moderate Shift ({drift['sample_count']} samples)")
        elif status == "ALERT":
            st.error(f"Health Status: Drift Alert ({drift['sample_count']} samples)")
        else:
            st.info(
                f"Waiting for more logged scores in {active_mode} mode ({drift['sample_count']} of {drift['min_samples']} needed). "
                "Click 'Predict Churn Risk' in Tab 2, enable logging in Tab 3, or simulate sample traffic below."
            )
            if st.button("Simulate 25 Sample Calls", width="content"):
                sim_df = sample_df.head(25).copy()
                X_sim = prepare_inference_df(sim_df, mode_bundle["feature_columns"])
                X_sim_proc = mode_bundle["preprocessor"].transform(X_sim)
                sim_probs = mode_bundle["model"].predict_proba(X_sim_proc)[:, 1]
                sim_records = []
                for idx in range(len(sim_df)):
                    row_dict = sim_df.iloc[idx].to_dict()
                    prob = float(sim_probs[idx])
                    rev = _coerce_float(row_dict.get("MonthlyRevenue"), 0.0)
                    roi_info = calculate_customer_roi(
                        monthly_revenue=rev,
                        tenure=_coerce_float(row_dict.get("MonthsInService"), 12.0),
                        contact_cost=contact_cost_usd,
                        success_rate=success_rate,
                    )
                    uplift_seg = classify_uplift_quadrant(prob)
                    sim_records.append(
                        {
                            "customer_id": str(row_dict.get("CustomerID", f"SIM_{idx}")),
                            "mode": active_mode,
                            "payload": {**row_dict, **X_sim.iloc[idx].to_dict()},
                            "churn_prob": prob,
                            "will_churn": bool(prob >= recommended_cutoff),
                            "risk_level": "HIGH" if prob >= PERSUADABLE_UPPER_PROB else ("MEDIUM" if prob >= PERSUADABLE_LOWER_PROB else "LOW"),
                            "uplift_segment": uplift_seg,
                            "recommended_cutoff": recommended_cutoff,
                            "ltv_usd": roi_info["ltv_usd"],
                            "intervention_cost_usd": roi_info["retention_cost_usd"],
                            "expected_roi": roi_info["roi"],
                            "latency_ms": 1.2,
                            "model_version": MODEL_VERSION,
                        }
                    )
                store.log_batch_predictions(sim_records)
                st.rerun()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Logged Scores", f"{summary['total_predictions']:,}", delta=f"Mode: {active_mode}", delta_color="off")
        m2.metric("Flagged Share", f"{summary['flag_rate']:.1%}", delta=f"{summary['flagged_count']:,} flagged", delta_color="off")
        m3.metric("Avg Churn Risk", f"{summary['avg_churn_prob']:.1%}", delta=f"Outcomes: {summary['outcomes_recorded']:,}", delta_color="off")
        m4.metric("Speed (Avg / P95)", f"{summary['avg_latency_ms']:.1f} ms", delta=f"P95: {summary['p95_latency_ms']:.1f} ms", delta_color="off")

        if drift["prediction_drift"] is not None:
            st.plotly_chart(build_score_shift_figure(drift["prediction_drift"]), width="stretch")

            with st.expander("View Feature Shift Details (PSI & KS)", expanded=False):
                d1, d2 = st.columns(2)
                with d1:
                    st.markdown("**Numeric Feature Shift**")
                    num_df = pd.DataFrame(drift["numeric_drift"]).head(15)
                    if not num_df.empty:
                        num_df["feature"] = num_df["feature"].map(humanize_feature_name)
                        num_show = num_df[["feature", "psi", "status", "current_mean", "reference_mean", "current_missing_rate"]].rename(
                            columns={
                                "feature": "Feature",
                                "psi": "Drift (PSI)",
                                "status": "Status",
                                "current_mean": "Live Avg",
                                "reference_mean": "Baseline Avg",
                                "current_missing_rate": "Missing %",
                            }
                        )
                        st.dataframe(
                            num_show.style.format(
                                {"Drift (PSI)": "{:.3f}", "Live Avg": "{:,.2f}", "Baseline Avg": "{:,.2f}", "Missing %": "{:.1%}"}
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                with d2:
                    st.markdown("**Category Shift**")
                    cat_df = pd.DataFrame(drift["categorical_drift"]).head(15)
                    if not cat_df.empty:
                        cat_df["feature"] = cat_df["feature"].map(humanize_feature_name)
                        cat_show = cat_df[["feature", "psi", "tvd", "status", "current_missing_rate"]].rename(
                            columns={
                                "feature": "Feature",
                                "psi": "Drift (PSI)",
                                "tvd": "Category Diff",
                                "status": "Status",
                                "current_missing_rate": "Missing %",
                            }
                        )
                        st.dataframe(
                            cat_show.style.format({"Drift (PSI)": "{:.3f}", "Category Diff": "{:.3f}", "Missing %": "{:.1%}"}),
                            width="stretch",
                            hide_index=True,
                        )

        if drift.get("delayed_outcomes"):
            out = drift["delayed_outcomes"]
            with st.expander("Realized Campaign Results (USD)", expanded=True):
                o1, o2, o3, o4 = st.columns(4)
                o1.metric("Actual Churn Rate", f"{out['realized_churn_rate']:.1%}")
                o2.metric("Precision / Recall", f"{out['precision']:.2f} / {out['recall']:.2f}")
                o3.metric("Offer Acceptance", f"{out['realized_acceptance_rate']:.1%}" if out["realized_acceptance_rate"] is not None else "N/A")
                o4.metric("Realized Net Profit", format_usd(out["realized_net_profit_usd"], 2), delta=f"ROI: {out['realized_roi']:.2f}x")


if __name__ == "__main__":
    render_dashboard()
