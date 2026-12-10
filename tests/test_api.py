"""Integration tests for the FastAPI Cell2Cell churn prediction & monitoring service."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.api import app


def _sample_customer(customer_id: str = "API_TEST_01", revenue: float = 75.0, care: float = 3.0) -> dict:
    return {
        "CustomerID": customer_id,
        "MonthlyRevenue": revenue,
        "MonthlyMinutes": 450.0,
        "TotalRecurringCharge": 60.0,
        "CustomerCareCalls": care,
        "DroppedCalls": 4.0,
        "BlockedCalls": 1.0,
        "MonthsInService": 14,
        "CurrentEquipmentDays": 520,
        "PercChangeMinutes": -80.0,
        "UniqueSubs": 2,
        "HandsetPrice": "Unknown",
        "ServiceArea": None,
        "AgeHH1": 42,
        "CreditRating": "3-Good",
    }


def test_api_end_to_end_predict_batch_outcomes_and_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PREDICTIONS_DB_PATH", str(tmp_path / "api_test.db"))
    client = TestClient(app)

    # 1. Health & model info
    health = client.get("/")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "running"
    assert h_json["model_loaded"] is True

    info = client.get("/model/info")
    assert info.status_code == 200
    i_json = info.json()
    assert i_json["calibration_method"] == "sigmoid"
    assert i_json["recommended_topk"] == pytest.approx(0.30)
    assert len(i_json["shap_top_features"]) == 10
    assert len(i_json["topk_test_summary"]) == 5

    # 2. Single prediction with "Unknown" HandsetPrice & missing ServiceArea
    pred_resp = client.post("/predict", json=_sample_customer())
    assert pred_resp.status_code == 200
    p_json = pred_resp.json()
    assert 0.0 <= p_json["churn_probability"] <= 1.0
    assert isinstance(p_json["will_churn"], bool)
    assert len(p_json["shap_top_drivers"]) == 5
    assert p_json["ltv_inr"] > 0.0
    assert p_json["intervention_cost_inr"] >= 100.0
    pid = p_json["prediction_id"]

    # 3. Delayed outcome recording + validation guards
    bad_out = client.post("/outcomes", json={"actual_churn": 1})
    assert bad_out.status_code == 422

    missing_out = client.post("/outcomes", json={"prediction_id": 999999, "actual_churn": 1})
    assert missing_out.status_code == 404

    ok_out = client.post(
        "/outcomes",
        json={"prediction_id": pid, "actual_churn": 1, "offer_sent": True, "offer_accepted": False},
    )
    assert ok_out.status_code == 200
    assert ok_out.json()["updated_rows"] == 1

    # 4. Drift guard (< 20 logged predictions)
    drift_small = client.get("/monitoring/drift")
    assert drift_small.status_code == 200
    assert drift_small.json()["status"] == "INSUFFICIENT_DATA"

    # 5. Batch prediction (25 customers -> Top-40% = 10 targeted, pushes store > 20 records)
    batch_customers = [
        _sample_customer(customer_id=f"BATCH_{idx}", revenue=30.0 + idx * 4.0, care=float(idx % 6))
        for idx in range(25)
    ]
    batch_resp = client.post("/predict/batch", json={"customers": batch_customers, "top_k": 0.40})
    assert batch_resp.status_code == 200
    b_json = batch_resp.json()
    assert len(b_json["results"]) == 25
    assert b_json["campaign_summary"]["targeted_count"] == 10
    assert b_json["campaign_summary"]["total_investment_inr"] > 0.0

    # 6. Metrics & Drift (>= 20 records now)
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    m_json = metrics_resp.json()
    assert m_json["total_predictions"] == 26
    assert m_json["outcomes_recorded"] == 1

    drift_full = client.get("/monitoring/drift")
    assert drift_full.status_code == 200
    d_json = drift_full.json()
    assert d_json["sample_count"] == 26
    assert d_json["status"] in {"OK", "WARN", "ALERT"}
    assert d_json["prediction_drift"] is not None
    assert d_json["delayed_outcomes"]["outcomes_count"] == 1
