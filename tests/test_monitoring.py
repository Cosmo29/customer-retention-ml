"""Unit tests for SQLite PredictionStore (USD schema + migration) and drift monitoring."""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.core.data_loader import clean_data, engineer_features, load_data
from backend.models.classifier import build_reference_profile, prepare_feature_matrix
from backend.monitoring.drift import compute_drift_report
from backend.utils.store import PredictionStore


def _build_ref_and_sample():
    raw = load_data("data/cell2celltrain.csv").head(300)
    df = engineer_features(clean_data(raw))
    X = prepare_feature_matrix(df, include_retention_features=False)
    rng = np.random.default_rng(42)
    ref_probs = rng.uniform(0.10, 0.50, size=len(X))
    ref_profile = build_reference_profile(X_train_raw=X, train_probs=ref_probs, n_bins=10)
    return X, ref_probs, ref_profile


def test_prediction_store_migrates_legacy_schema_and_tracks_usd_modes(tmp_path: Path):
    db_path = tmp_path / "predictions.db"

    # Seed an older USD table without treatment_group column (must preserve rows via ALTER TABLE)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_version TEXT NOT NULL DEFAULT 'cell2cell-xgb-usd',
                customer_id TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'proactive',
                payload_json TEXT NOT NULL,
                churn_prob REAL NOT NULL,
                will_churn INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                uplift_segment TEXT NOT NULL DEFAULT 'PERSUADABLE',
                recommended_cutoff REAL NOT NULL,
                ltv_usd REAL NOT NULL,
                intervention_cost_usd REAL NOT NULL,
                expected_roi REAL NOT NULL,
                latency_ms REAL NOT NULL,
                actual_churn INTEGER,
                offer_sent INTEGER,
                offer_accepted INTEGER,
                outcome_updated_at TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO predictions (
                timestamp, customer_id, mode, payload_json, churn_prob, will_churn,
                risk_level, uplift_segment, recommended_cutoff, ltv_usd,
                intervention_cost_usd, expected_roi, latency_ms
            ) VALUES (
                '2026-01-01T00:00:00+00:00', 'LEGACY_PRE_AB', 'proactive', '{}', 0.42, 1,
                'MEDIUM', 'PERSUADABLE', 0.30, 300.0, 14.0, 3.0, 5.0
            )
            """
        )
        conn.commit()

    store = PredictionStore(db_path=db_path)

    pid1 = store.log_prediction(
        customer_id="CUST_1",
        payload={"MonthlyRevenue": 60.0, "ServiceArea": "SEAPOR503"},
        churn_prob=0.55,
        will_churn=True,
        risk_level="MEDIUM",
        recommended_cutoff=0.35,
        ltv_usd=360.0,
        intervention_cost_usd=16.4,
        expected_roi=4.5,
        latency_ms=12.5,
        mode="proactive",
        uplift_segment="PERSUADABLE",
        treatment_group="TREATMENT",
    )
    batch_ids = store.log_batch_predictions(
        [
            {
                "customer_id": "CUST_2",
                "mode": "proactive",
                "payload": {"MonthlyRevenue": 30.0},
                "churn_prob": 0.20,
                "will_churn": False,
                "risk_level": "LOW",
                "uplift_segment": "SURE_THING",
                "treatment_group": "CONTROL_NO_OFFER",
                "recommended_cutoff": 0.35,
                "ltv_usd": 180.0,
                "intervention_cost_usd": 0.0,
                "expected_roi": 0.0,
                "latency_ms": 5.0,
            },
            {
                "customer_id": "CUST_3",
                "mode": "reactive",
                "payload": {"MonthlyRevenue": 90.0},
                "churn_prob": 0.78,
                "will_churn": True,
                "risk_level": "HIGH",
                "uplift_segment": "LOST_CAUSE",
                "treatment_group": "NONE",
                "recommended_cutoff": 0.35,
                "ltv_usd": 540.0,
                "intervention_cost_usd": 32.0,
                "expected_roi": 4.9,
                "latency_ms": 8.0,
            },
        ]
    )
    assert pid1 == 2
    assert len(batch_ids) == 2

    assert store.record_outcome(prediction_id=pid1, actual_churn=1, offer_sent=True, offer_accepted=False) == 1
    assert store.record_outcome(customer_id="CUST_3", actual_churn=0, offer_sent=True, offer_accepted=True) == 1

    pro_recent = store.get_recent_predictions(limit=10, mode="proactive")
    assert len(pro_recent) == 3
    assert all(r["mode"] == "proactive" for r in pro_recent)
    assert any(r["customer_id"] == "LEGACY_PRE_AB" and r["treatment_group"] == "NONE" for r in pro_recent)

    summary_all = store.get_metrics_summary()
    assert summary_all["total_predictions"] == 4
    assert summary_all["flagged_count"] == 3
    assert summary_all["mode_counts"] == {"proactive": 3, "reactive": 1}
    assert summary_all["uplift_counts"] == {"LOST_CAUSE": 1, "PERSUADABLE": 2, "SURE_THING": 1}
    assert summary_all["treatment_group_counts"] == {"CONTROL_NO_OFFER": 1, "NONE": 2, "TREATMENT": 1}
    assert summary_all["flagged_ltv_at_risk_usd"] == pytest.approx(1200.0)
    assert summary_all["flagged_investment_usd"] == pytest.approx(62.4)
    assert summary_all["realized_churn_rate"] == pytest.approx(0.5)
    assert summary_all["realized_acceptance_rate"] == pytest.approx(0.5)

    summary_pro = store.get_metrics_summary(mode="proactive")
    assert summary_pro["total_predictions"] == 3
    assert summary_pro["flagged_ltv_at_risk_usd"] == pytest.approx(660.0)


def test_compute_drift_report_guard_ok_alert_and_mode_outcomes():
    X, ref_probs, ref_profile = _build_ref_and_sample()

    # 1. Minimum sample guard (<20)
    few_records = [
        {"mode": "proactive", "payload": X.iloc[i].to_dict(), "churn_prob": float(ref_probs[i]), "will_churn": 0}
        for i in range(10)
    ]
    guard_report = compute_drift_report(few_records, ref_profile, min_samples=20, mode="proactive")
    assert guard_report["status"] == "INSUFFICIENT_DATA"
    assert guard_report["mode"] == "proactive"
    assert guard_report["sample_count"] == 10

    # 2. Clean in-distribution sample + A/B treatment_group + mixed reactive rows
    clean_records = []
    for i in range(len(X)):
        is_control = i % 5 == 0
        # Treatment retains 80%, Control retains 60% -> +0.20 incremental retention lift
        actual_churn = int((i % 5) in (0, 1)) if is_control else int((i % 5) == 1)
        clean_records.append(
            {
                "mode": "proactive",
                "payload": X.iloc[i].to_dict(),
                "churn_prob": float(ref_probs[i]),
                "will_churn": int(ref_probs[i] >= 0.35),
                "treatment_group": "CONTROL_NO_OFFER" if is_control else "TREATMENT",
                "ltv_usd": 350.0,
                "expected_roi": 0.0 if is_control else 4.0,
                "actual_churn": actual_churn,
                "offer_sent": int((not is_control) and ref_probs[i] >= 0.35),
                "offer_accepted": int((not is_control) and ref_probs[i] >= 0.35 and (i % 2 == 0)),
            }
        )
    # Add 5 reactive records that should be excluded when mode="proactive"
    for i in range(5):
        clean_records.append(
            {
                "mode": "reactive",
                "payload": {"MonthlyRevenue": 999.0},
                "churn_prob": 0.95,
                "will_churn": 1,
                "ltv_usd": 500.0,
                "expected_roi": 3.0,
                "actual_churn": 1,
            }
        )

    ok_report = compute_drift_report(clean_records, ref_profile, min_samples=20, mode="proactive")
    assert ok_report["overall_status"] == "OK"
    assert ok_report["sample_count"] == len(X)
    assert ok_report["prediction_drift"]["psi"] <= 0.10
    assert ok_report["delayed_outcomes"] is not None
    assert ok_report["delayed_outcomes"]["mode"] == "proactive"
    assert ok_report["delayed_outcomes"]["outcomes_count"] == len(X)
    assert "realized_net_profit_usd" in ok_report["delayed_outcomes"]
    assert ok_report["delayed_outcomes"]["roc_auc"] is not None
    ab = ok_report["delayed_outcomes"]["ab_causal_uplift"]
    assert ab is not None
    assert ab["treated_count"] == 240
    assert ab["control_count"] == 60
    assert ab["control_retention_rate"] == pytest.approx(0.0)
    assert ab["treated_retention_rate"] == pytest.approx(0.75)
    assert ab["incremental_retention_lift"] == pytest.approx(0.75)

    # 3. Shifted sample -> ALERT
    shifted_records = []
    for i in range(60):
        payload = X.iloc[i].to_dict()
        payload["MonthlyRevenue"] = 999.0
        payload["ServiceArea"] = "BRAND_NEW_DRIFT_AREA"
        shifted_records.append(
            {
                "mode": "proactive",
                "payload": payload,
                "churn_prob": 0.92,
                "will_churn": 1,
            }
        )
    alert_report = compute_drift_report(shifted_records, ref_profile, min_samples=20, mode="proactive")
    assert alert_report["overall_status"] == "ALERT"
    assert alert_report["prediction_drift"]["status"] == "ALERT"
    assert alert_report["prediction_drift"]["psi"] > 0.25
