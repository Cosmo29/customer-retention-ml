"""Unit tests for SQLite PredictionStore and data/prediction drift monitoring."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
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


def test_prediction_store_crud_and_metrics(tmp_path: Path):
    db_path = tmp_path / "predictions.db"
    store = PredictionStore(db_path=db_path)

    pid1 = store.log_prediction(
        customer_id="CUST_1",
        payload={"MonthlyRevenue": 60.0, "ServiceArea": "SEAPOR503"},
        churn_prob=0.55,
        will_churn=True,
        risk_level="MEDIUM",
        recommended_cutoff=0.35,
        ltv_inr=20_000.0,
        intervention_cost_inr=400.0,
        expected_roi=19.0,
        latency_ms=12.5,
    )
    batch_ids = store.log_batch_predictions(
        [
            {
                "customer_id": "CUST_2",
                "payload": {"MonthlyRevenue": 30.0},
                "churn_prob": 0.20,
                "will_churn": False,
                "risk_level": "LOW",
                "recommended_cutoff": 0.35,
                "ltv_inr": 10_000.0,
                "intervention_cost_inr": 200.0,
                "expected_roi": 19.0,
                "latency_ms": 5.0,
            },
            {
                "customer_id": "CUST_3",
                "payload": {"MonthlyRevenue": 90.0},
                "churn_prob": 0.78,
                "will_churn": True,
                "risk_level": "HIGH",
                "recommended_cutoff": 0.35,
                "ltv_inr": 30_000.0,
                "intervention_cost_inr": 700.0,
                "expected_roi": 16.0,
                "latency_ms": 8.0,
            },
        ]
    )
    assert pid1 == 1
    assert len(batch_ids) == 2

    assert store.record_outcome(prediction_id=pid1, actual_churn=1, offer_sent=True, offer_accepted=False) == 1
    assert store.record_outcome(customer_id="CUST_3", actual_churn=0, offer_sent=True, offer_accepted=True) == 1

    recent = store.get_recent_predictions(limit=10)
    assert len(recent) == 3
    assert recent[0]["customer_id"] == "CUST_3"
    assert recent[0]["payload"]["MonthlyRevenue"] == 90.0

    summary = store.get_metrics_summary()
    assert summary["total_predictions"] == 3
    assert summary["flagged_count"] == 2
    assert summary["outcomes_recorded"] == 2
    assert summary["realized_churn_rate"] == pytest.approx(0.5)
    assert summary["realized_acceptance_rate"] == pytest.approx(0.5)
    assert summary["p95_latency_ms"] >= 8.0


def test_compute_drift_report_guard_ok_alert_and_outcomes():
    X, ref_probs, ref_profile = _build_ref_and_sample()

    # 1. Minimum sample guard (<20)
    few_records = [
        {"payload": X.iloc[i].to_dict(), "churn_prob": float(ref_probs[i]), "will_churn": 0}
        for i in range(10)
    ]
    guard_report = compute_drift_report(few_records, ref_profile, min_samples=20)
    assert guard_report["status"] == "INSUFFICIENT_DATA"
    assert guard_report["sample_count"] == 10

    # 2. Clean in-distribution sample -> OK
    clean_records = []
    for i in range(len(X)):
        clean_records.append(
            {
                "payload": X.iloc[i].to_dict(),
                "churn_prob": float(ref_probs[i]),
                "will_churn": int(ref_probs[i] >= 0.35),
                "ltv_inr": 18_000.0,
                "expected_roi": 10.0,
                "actual_churn": int(i % 3 == 0),
                "offer_sent": int(ref_probs[i] >= 0.35),
                "offer_accepted": int(ref_probs[i] >= 0.35 and (i % 2 == 0)),
            }
        )
    ok_report = compute_drift_report(clean_records, ref_profile, min_samples=20)
    assert ok_report["overall_status"] == "OK"
    assert ok_report["prediction_drift"]["psi"] <= 0.10
    assert ok_report["delayed_outcomes"] is not None
    assert ok_report["delayed_outcomes"]["outcomes_count"] == len(X)
    assert ok_report["delayed_outcomes"]["roc_auc"] is not None

    # 3. Shifted sample -> ALERT
    shifted_records = []
    for i in range(60):
        payload = X.iloc[i].to_dict()
        payload["MonthlyRevenue"] = 999.0  # Extreme numeric shift
        payload["ServiceArea"] = "BRAND_NEW_DRIFT_AREA"
        shifted_records.append(
            {
                "payload": payload,
                "churn_prob": 0.92,  # Extreme prediction shift
                "will_churn": 1,
            }
        )
    alert_report = compute_drift_report(shifted_records, ref_profile, min_samples=20)
    assert alert_report["overall_status"] == "ALERT"
    assert alert_report["prediction_drift"]["status"] == "ALERT"
    assert alert_report["prediction_drift"]["psi"] > 0.25
