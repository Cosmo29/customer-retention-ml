"""Integration tests for dual-mode FastAPI churn prediction, Persuadables batching, and drift."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import backend.api as api_module
from backend.api import app
from scripts.train import run_training_pipeline


@pytest.fixture(scope="module", autouse=True)
def ensure_model_artifact(tmp_path_factory: pytest.TempPathFactory):
    """Ensure API tests have a model bundle even in clean CI without gitignored artifacts/."""
    real_path = ROOT_DIR / "artifacts" / "churn_model.joblib"
    if real_path.exists():
        yield
        return

    tmp_dir = tmp_path_factory.mktemp("ci_api_bundle")
    run_training_pipeline(
        data_path=ROOT_DIR / "data" / "cell2celltrain.csv",
        n_trials=1,
        cv_splits=2,
        artifacts_dir=tmp_dir / "artifacts",
        figures_dir=tmp_dir / "figures",
        max_rows=250,
    )
    orig_path = api_module.MODEL_PATH
    api_module.MODEL_PATH = tmp_dir / "artifacts" / "churn_model.joblib"
    api_module._bundle_cache = None
    try:
        yield
    finally:
        api_module.MODEL_PATH = orig_path
        api_module._bundle_cache = None


def _sample_customer(
    customer_id: str = "API_TEST_01",
    revenue: float = 75.0,
    care: float = 3.0,
    mode: str = "proactive",
    ret_calls: int = 0,
    made_ret: str = "No",
) -> dict:
    return {
        "CustomerID": customer_id,
        "mode": mode,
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
        "RetentionCalls": ret_calls,
        "RetentionOffersAccepted": 0,
        "MadeCallToRetentionTeam": made_ret,
    }


def test_api_dual_mode_predict_batch_persuadables_outcomes_and_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("PREDICTIONS_DB_PATH", str(tmp_path / "api_test.db"))
    client = TestClient(app)

    # 1. Health & dual-mode info
    health = client.get("/")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "running"
    assert h_json["model_loaded"] is True
    assert h_json["currency"] == "USD"
    assert set(h_json["available_modes"]) == {"proactive", "reactive"}

    info_pro = client.get("/model/info?mode=proactive").json()
    info_rea = client.get("/model/info?mode=reactive").json()
    assert info_pro["include_retention_features"] is False
    assert info_pro["contact_cost_usd"] == pytest.approx(2.0)
    assert info_rea["include_retention_features"] is True
    assert info_rea["contact_cost_usd"] == pytest.approx(5.0)
    assert len(info_pro["persuadables_test_summary"]) >= 4

    # 2. Verify proactive ignores retention-call features while reactive responds to them
    pro_no_call = client.post("/predict", json=_sample_customer(mode="proactive", ret_calls=0, made_ret="No")).json()
    pro_with_call = client.post("/predict", json=_sample_customer(mode="proactive", ret_calls=3, made_ret="Yes")).json()
    assert pro_no_call["churn_probability"] == pytest.approx(pro_with_call["churn_probability"])
    assert pro_no_call["currency"] == "USD"
    assert pro_no_call["uplift_segment"] in {"SURE_THING", "PERSUADABLE", "LOST_CAUSE"}
    assert pro_no_call["outreach_tier"] in {"NO_OFFER", "LOW_COST_CHECKIN", "PAID_RETENTION_OFFER", "ESCALATED_REVIEW"}
    assert "prob_weighted_roi" in pro_no_call
    assert len(pro_no_call["shap_top_drivers"]) == 5

    # Compare Paid-Tier retention cost (proactive $2 vs reactive $5 contact) with min_roi=0.0 on high-risk account
    paid_sample_pro = {
        **_sample_customer(mode="proactive", revenue=120.0, care=0.0, ret_calls=3, made_ret="Yes"),
        "MonthsInService": 11,
        "MonthlyMinutes": 180.0,
        "CurrentEquipmentDays": 750,
        "PercChangeMinutes": -300.0,
        "DroppedCalls": 10.0,
        "min_roi": 0.0,
    }
    paid_sample_rea = {**paid_sample_pro, "mode": "reactive"}
    pro_paid = client.post("/predict", json=paid_sample_pro).json()
    rea_paid = client.post("/predict", json=paid_sample_rea).json()
    rea_no_call = client.post("/predict", json=_sample_customer(mode="reactive", ret_calls=0, made_ret="No")).json()
    rea_with_call = client.post("/predict", json=_sample_customer(mode="reactive", ret_calls=3, made_ret="Yes")).json()
    pro_cols = set(api_module.get_model_bundle()["modes"]["proactive"]["feature_columns"])
    rea_cols = set(api_module.get_model_bundle()["modes"]["reactive"]["feature_columns"])
    assert "RetentionCalls" not in pro_cols
    assert {"RetentionCalls", "MadeCallToRetentionTeam", "made_retention_call"}.issubset(rea_cols)
    if (ROOT_DIR / "artifacts" / "churn_model.joblib").exists():
        assert rea_no_call["churn_probability"] != pytest.approx(rea_with_call["churn_probability"])
        assert pro_paid["outreach_tier"] == "PAID_RETENTION_OFFER"
        assert rea_paid["outreach_tier"] == "PAID_RETENTION_OFFER"
        assert rea_paid["intervention_cost_usd"] > pro_paid["intervention_cost_usd"]

    # Explicit two-tier check: high min_roi forces LOW_COST_CHECKIN ($0.25) when Persuadable
    tier_checkin = client.post("/predict", json={**paid_sample_pro, "min_roi": 100.0}).json()
    assert tier_checkin["outreach_tier"] != "PAID_RETENTION_OFFER"
    if (ROOT_DIR / "artifacts" / "churn_model.joblib").exists() or tier_checkin["uplift_segment"] == "PERSUADABLE":
        assert tier_checkin["outreach_tier"] == "LOW_COST_CHECKIN"
        assert tier_checkin["intervention_cost_usd"] == pytest.approx(0.25)

    # 3. Delayed outcome recording + validation guards
    assert client.post("/outcomes", json={"actual_churn": 1}).status_code == 422
    assert client.post("/outcomes", json={"prediction_id": 999999, "actual_churn": 1}).status_code == 404

    ok_out = client.post(
        "/outcomes",
        json={
            "prediction_id": pro_no_call["prediction_id"],
            "actual_churn": 1,
            "offer_sent": True,
            "offer_accepted": False,
        },
    )
    assert ok_out.status_code == 200
    assert ok_out.json()["updated_rows"] == 1

    # 4. Drift guard (< 20 logged predictions in proactive mode)
    drift_small = client.get("/monitoring/drift?mode=proactive")
    assert drift_small.status_code == 200
    assert drift_small.json()["status"] == "INSUFFICIENT_DATA"

    # 5. Batch prediction in both "persuadables" and "topk" targeting modes
    batch_customers = [
        _sample_customer(customer_id=f"BATCH_{idx}", revenue=30.0 + idx * 4.0, care=float(idx % 6))
        for idx in range(25)
    ]
    pers_resp = client.post(
        "/predict/batch",
        json={"customers": batch_customers, "mode": "proactive", "targeting_mode": "persuadables"},
    )
    assert pers_resp.status_code == 200
    pers_json = pers_resp.json()
    assert pers_json["targeting_mode"] == "persuadables"
    assert pers_json["currency"] == "USD"
    assert pers_json["campaign_summary"]["spend_saved_vs_blanket_usd"] >= 0.0
    assert "outreach_tier_counts" in pers_json["campaign_summary"]
    assert pers_json["campaign_summary"]["min_roi"] == pytest.approx(1.0)
    assert all("outreach_tier" in r for r in pers_json["results"])

    topk_resp = client.post(
        "/predict/batch",
        json={"customers": batch_customers, "mode": "proactive", "targeting_mode": "topk", "top_k": 0.40},
    )
    assert topk_resp.status_code == 200
    topk_json = topk_resp.json()
    assert topk_json["campaign_summary"]["targeted_count"] == 10

    # 6. Metrics & Drift (>= 20 proactive records now)
    metrics_pro = client.get("/metrics?mode=proactive").json()
    assert metrics_pro["total_predictions"] == 54
    assert metrics_pro["outcomes_recorded"] == 1
    assert "treatment_group_counts" in metrics_pro

    drift_full = client.get("/monitoring/drift?mode=proactive")
    assert drift_full.status_code == 200
    d_json = drift_full.json()
    assert d_json["mode"] == "proactive"
    assert d_json["sample_count"] == 54
    assert d_json["status"] in {"OK", "WARN", "ALERT"}
    assert d_json["prediction_drift"] is not None
    assert d_json["delayed_outcomes"]["outcomes_count"] == 1


def test_api_auth_key_and_ab_holdout_capacity_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("PREDICTIONS_DB_PATH", str(tmp_path / "auth_ab_test.db"))
    monkeypatch.setenv("RETENTION_API_KEY", "secret-test-key")
    client = TestClient(app)

    # Public health remains accessible without key
    assert client.get("/").status_code == 200

    # Protected endpoints reject missing/wrong X-API-Key
    assert client.post("/predict", json=_sample_customer()).status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "wrong"}).status_code == 401

    headers = {"X-API-Key": "secret-test-key"}
    # Single predict with holdout_rate=0.50 assigns valid treatment_group
    p_resp = client.post("/predict", json={**_sample_customer(), "holdout_rate": 0.50}, headers=headers)
    assert p_resp.status_code == 200
    p_json = p_resp.json()
    assert p_json["treatment_group"] in {"TREATMENT", "CONTROL_NO_OFFER", "NONE"}
    if p_json["treatment_group"] == "CONTROL_NO_OFFER":
        assert p_json["intervention_cost_usd"] == 0.0
        assert p_json["expected_roi"] == 0.0

    # Batch predict with max_targets capacity cap + holdout_rate
    batch_customers = [
        _sample_customer(customer_id=f"AB_BATCH_{idx}", revenue=40.0 + idx * 5.0, care=float(idx % 5))
        for idx in range(20)
    ]
    b_resp = client.post(
        "/predict/batch",
        json={
            "customers": batch_customers,
            "mode": "proactive",
            "targeting_mode": "persuadables",
            "max_targets": 4,
            "holdout_rate": 0.25,
        },
        headers=headers,
    )
    assert b_resp.status_code == 200
    b_json = b_resp.json()
    summary = b_json["campaign_summary"]
    assert summary["max_targets"] == 4
    assert summary["targeted_count"] + summary["control_holdout_count"] <= 4
    assert all("treatment_group" in r for r in b_json["results"])

    # Record outcome on treated and control rows if present and verify ab_causal_uplift
    treated_rows = [r for r in b_json["results"] if r["treatment_group"] == "TREATMENT"]
    control_rows = [r for r in b_json["results"] if r["treatment_group"] == "CONTROL_NO_OFFER"]
    if treated_rows and control_rows:
        client.post(
            "/outcomes",
            json={"prediction_id": treated_rows[0]["prediction_id"], "actual_churn": 0, "offer_sent": True, "offer_accepted": True},
            headers=headers,
        )
        client.post(
            "/outcomes",
            json={"prediction_id": control_rows[0]["prediction_id"], "actual_churn": 1, "offer_sent": False, "offer_accepted": False},
            headers=headers,
        )
        drift_ab = client.get("/monitoring/drift?mode=proactive&min_samples=5", headers=headers).json()
        assert drift_ab["delayed_outcomes"]["ab_causal_uplift"] is not None
        assert drift_ab["delayed_outcomes"]["ab_causal_uplift"]["incremental_retention_lift"] == pytest.approx(1.0)
