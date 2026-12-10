"""FastAPI service for Cell2Cell churn prediction, SHAP explanations, Top-K batch targeting, and drift monitoring."""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import CONTACT_COST_INR, OFFER_SUCCESS_RATE, RECOMMENDED_TOPK
from backend.core.data_loader import prepare_inference_df
from backend.models.classifier import explain_single_prediction
from backend.monitoring.drift import compute_drift_report
from backend.utils.business_metrics import calculate_customer_roi, get_retention_strategy
from backend.utils.store import DEFAULT_DB_PATH, PredictionStore

MODEL_PATH = ROOT_DIR / "artifacts" / "churn_model.joblib"
MODEL_VERSION = "cell2cell-xgb-v1"

app = FastAPI(title="Cell2Cell Customer Retention API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_bundle_cache: dict[str, Any] | None = None
_store_cache: dict[str, PredictionStore] = {}


def get_model_bundle() -> dict[str, Any]:
    """Load and cache the trained model bundle from artifacts/churn_model.joblib."""
    global _bundle_cache
    if _bundle_cache is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Trained model artifact not found. Run scripts/train.py first.",
            )
        _bundle_cache = joblib.load(MODEL_PATH)
    return _bundle_cache


def get_store() -> PredictionStore:
    """Return PredictionStore keyed by current PREDICTIONS_DB_PATH env var."""
    db_path = os.getenv("PREDICTIONS_DB_PATH") or str(DEFAULT_DB_PATH)
    if db_path not in _store_cache:
        _store_cache[db_path] = PredictionStore(db_path=db_path)
    return _store_cache[db_path]


def get_recommended_cutoff(bundle: dict[str, Any]) -> float:
    """Resolve the Top-30% probability cutoff from training summary, with fallback."""
    recommended_k = float(bundle.get("recommended_topk", RECOMMENDED_TOPK))
    for row in bundle.get("topk_test_summary", []):
        if abs(float(row.get("k_fraction", -1.0)) - recommended_k) < 1e-6:
            return float(row["cutoff_probability"])
    return float(bundle.get("optimal_threshold", 0.35))


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="allow")

    CustomerID: str | int = "API_USER"
    MonthlyRevenue: float = Field(..., description="Monthly revenue in USD")
    MonthlyMinutes: float = Field(..., ge=0.0, description="Monthly minutes of usage")
    TotalRecurringCharge: float = Field(..., description="Monthly recurring charge in USD")
    CustomerCareCalls: float = Field(..., ge=0.0, description="Mean monthly customer care calls")
    DroppedCalls: float = Field(0.0, ge=0.0)
    BlockedCalls: float = Field(0.0, ge=0.0)
    DroppedBlockedCalls: float | None = Field(None, ge=0.0)
    MonthsInService: float = Field(..., ge=1.0, description="Tenure in months")
    CurrentEquipmentDays: float = Field(..., description="Age of current handset in days")
    PercChangeMinutes: float = 0.0
    UniqueSubs: int = Field(1, ge=1)
    HandsetPrice: str | float | None = "Unknown"
    ServiceArea: str | None = None
    AgeHH1: float | None = None
    CreditRating: str | None = None
    OverageMinutes: float = Field(0.0, ge=0.0)


class BatchPredictRequest(BaseModel):
    customers: list[CustomerFeatures]
    top_k: float = Field(RECOMMENDED_TOPK, gt=0.0, le=1.0)


class OutcomeRequest(BaseModel):
    prediction_id: int | None = None
    customer_id: str | None = None
    actual_churn: int = Field(..., ge=0, le=1)
    offer_sent: bool | None = None
    offer_accepted: bool | None = None


@app.get("/")
def health_check() -> dict[str, Any]:
    """Health check endpoint reporting model readiness and version."""
    model_loaded = MODEL_PATH.exists()
    cutoff = None
    cal_method = None
    if model_loaded:
        bundle = get_model_bundle()
        cutoff = get_recommended_cutoff(bundle)
        cal_method = bundle.get("calibration_method")
    return {
        "status": "running",
        "model_loaded": model_loaded,
        "model_version": MODEL_VERSION,
        "calibration_method": cal_method,
        "recommended_cutoff": cutoff,
    }


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    """Return model metadata, holdout test metrics, Top-K summary, and SHAP drivers."""
    bundle = get_model_bundle()
    return {
        "model_version": MODEL_VERSION,
        "calibration_method": bundle["calibration_method"],
        "recommended_topk": float(bundle.get("recommended_topk", RECOMMENDED_TOPK)),
        "recommended_cutoff": get_recommended_cutoff(bundle),
        "test_metrics": bundle["test_metrics"],
        "topk_test_summary": bundle["topk_test_summary"],
        "shap_top_features": bundle["shap_top_features"],
    }


@app.post("/predict")
def predict_churn(customer: CustomerFeatures) -> dict[str, Any]:
    """Score a single customer, compute Top-5 SHAP drivers, and log prediction to SQLite."""
    t0 = time.perf_counter()
    bundle = get_model_bundle()
    store = get_store()

    payload = customer.model_dump()
    feature_columns = bundle["feature_columns"]
    cutoff = get_recommended_cutoff(bundle)

    try:
        X_inf = prepare_inference_df([payload], feature_columns)
        X_proc = bundle["preprocessor"].transform(X_inf)
        churn_prob = float(bundle["model"].predict_proba(X_proc)[0, 1])
        shap_drivers = explain_single_prediction(bundle, X_inf, top_n=5)
    except Exception as exc:
        logger.exception("Single prediction failure")
        raise HTTPException(status_code=400, detail=f"Inference error: {exc}") from exc

    will_churn = bool(churn_prob >= cutoff)
    strategy = get_retention_strategy(
        monthly_revenue=float(customer.MonthlyRevenue),
        churn_prob=churn_prob,
        tenure=float(customer.MonthsInService),
        threshold=cutoff,
        contact_cost=CONTACT_COST_INR,
        success_rate=OFFER_SUCCESS_RATE,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Enrich logged payload with engineered features so drift checks cover derived numeric cols too
    logged_payload = {**payload, **X_inf.iloc[0].to_dict()}
    prediction_id = store.log_prediction(
        customer_id=str(customer.CustomerID),
        payload=logged_payload,
        churn_prob=churn_prob,
        will_churn=will_churn,
        risk_level=strategy["risk_level"],
        recommended_cutoff=cutoff,
        ltv_inr=strategy["ltv"],
        intervention_cost_inr=strategy["retention_cost"],
        expected_roi=strategy["expected_roi"],
        latency_ms=latency_ms,
        model_version=MODEL_VERSION,
    )

    return {
        "prediction_id": prediction_id,
        "customer_id": str(customer.CustomerID),
        "churn_probability": churn_prob,
        "will_churn": will_churn,
        "recommended_cutoff": cutoff,
        "risk_level": strategy["risk_level"],
        "segment": strategy["segment"],
        "shap_top_drivers": shap_drivers,
        "ltv_inr": strategy["ltv"],
        "intervention_cost_inr": strategy["retention_cost"],
        "expected_net_profit_inr": strategy["expected_net_profit"],
        "expected_roi": strategy["expected_roi"],
        "recommended_actions": strategy["recommended_actions"],
        "latency_ms": latency_ms,
    }


@app.post("/predict/batch")
def predict_batch(request: BatchPredictRequest) -> dict[str, Any]:
    """Score a batch of customers vectorized, flag Top-K% by churn risk, and log to SQLite."""
    if not request.customers:
        raise HTTPException(status_code=400, detail="Customer list must not be empty.")

    t0 = time.perf_counter()
    bundle = get_model_bundle()
    store = get_store()

    raw_records = [c.model_dump() for c in request.customers]
    feature_columns = bundle["feature_columns"]

    try:
        X_inf = prepare_inference_df(raw_records, feature_columns)
        X_proc = bundle["preprocessor"].transform(X_inf)
        probs = bundle["model"].predict_proba(X_proc)[:, 1]
    except Exception as exc:
        logger.exception("Batch prediction failure")
        raise HTTPException(status_code=400, detail=f"Batch inference error: {exc}") from exc

    n_customers = len(raw_records)
    n_target = min(n_customers, max(1, int(round(float(request.top_k) * n_customers))))
    order = np.argsort(-probs, kind="mergesort")
    targeted_indices = set(int(i) for i in order[:n_target])
    batch_cutoff = float(probs[order[n_target - 1]])
    total_latency_ms = (time.perf_counter() - t0) * 1000.0
    per_row_latency_ms = total_latency_ms / float(n_customers)

    results: list[dict[str, Any]] = []
    store_records: list[dict[str, Any]] = []
    total_investment = 0.0
    expected_gross_saved = 0.0

    rank_map = {int(idx): rank + 1 for rank, idx in enumerate(order)}

    for idx, raw in enumerate(raw_records):
        prob = float(probs[idx])
        is_targeted = idx in targeted_indices
        rev = float(raw.get("MonthlyRevenue") or 0.0)
        tenure = raw.get("MonthsInService")
        roi_info = calculate_customer_roi(
            monthly_revenue=rev,
            tenure=float(tenure) if tenure is not None else None,
            contact_cost=CONTACT_COST_INR,
            success_rate=OFFER_SUCCESS_RATE,
        )
        risk_level = "HIGH" if prob >= 0.70 else ("MEDIUM" if is_targeted else "LOW")
        expected_saved_i = prob * roi_info["ltv"] * OFFER_SUCCESS_RATE
        expected_net_i = expected_saved_i - roi_info["retention_cost"]

        if is_targeted:
            total_investment += roi_info["retention_cost"]
            expected_gross_saved += expected_saved_i

        customer_id = str(raw.get("CustomerID", f"BATCH_{idx}"))
        item = {
            "customer_id": customer_id,
            "rank": rank_map[idx],
            "churn_probability": prob,
            "will_churn": is_targeted,
            "risk_level": risk_level,
            "segment": roi_info["segment"],
            "ltv_inr": roi_info["ltv"],
            "intervention_cost_inr": roi_info["retention_cost"],
            "expected_net_profit_inr": float(expected_net_i),
            "expected_roi": roi_info["roi"],
        }
        results.append(item)

        logged_payload = {**raw, **X_inf.iloc[idx].to_dict()}
        store_records.append(
            {
                "customer_id": customer_id,
                "payload": logged_payload,
                "churn_prob": prob,
                "will_churn": is_targeted,
                "risk_level": risk_level,
                "recommended_cutoff": batch_cutoff,
                "ltv_inr": roi_info["ltv"],
                "intervention_cost_inr": roi_info["retention_cost"],
                "expected_roi": roi_info["roi"],
                "latency_ms": per_row_latency_ms,
                "model_version": MODEL_VERSION,
            }
        )

    inserted_ids = store.log_batch_predictions(store_records)
    for item, pid in zip(results, inserted_ids):
        item["prediction_id"] = pid

    results.sort(key=lambda r: r["rank"])
    expected_net_profit = expected_gross_saved - total_investment
    expected_roi = expected_net_profit / total_investment if total_investment > 0 else 0.0

    return {
        "results": results,
        "campaign_summary": {
            "total_customers": n_customers,
            "top_k": float(request.top_k),
            "targeted_count": n_target,
            "cutoff_probability": batch_cutoff,
            "total_investment_inr": float(total_investment),
            "expected_gross_saved_inr": float(expected_gross_saved),
            "expected_net_profit_inr": float(expected_net_profit),
            "expected_roi": float(expected_roi),
            "latency_ms": float(total_latency_ms),
        },
    }


@app.post("/outcomes")
def record_outcome(outcome: OutcomeRequest) -> dict[str, Any]:
    """Attach delayed churn and retention offer outcomes to a logged prediction."""
    if outcome.prediction_id is None and outcome.customer_id is None:
        raise HTTPException(
            status_code=422,
            detail="Provide either 'prediction_id' or 'customer_id'.",
        )
    store = get_store()
    updated_rows = store.record_outcome(
        actual_churn=outcome.actual_churn,
        prediction_id=outcome.prediction_id,
        customer_id=outcome.customer_id,
        offer_sent=outcome.offer_sent,
        offer_accepted=outcome.offer_accepted,
    )
    if updated_rows == 0:
        raise HTTPException(status_code=404, detail="No matching prediction record found.")
    return {
        "status": "updated",
        "updated_rows": updated_rows,
        "prediction_id": outcome.prediction_id,
        "customer_id": outcome.customer_id,
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Return SQLite operational, business, and delayed-outcome metrics."""
    return get_store().get_metrics_summary()


@app.get("/monitoring/drift")
def get_drift_report(
    limit: int = Query(500, ge=1, le=5000),
    min_samples: int = Query(20, ge=5, le=500),
) -> dict[str, Any]:
    """Compute feature, prediction, and delayed-outcome drift against the training baseline."""
    bundle = get_model_bundle()
    records = get_store().get_recent_predictions(limit=limit)
    return compute_drift_report(
        records=records,
        reference_profile=bundle["reference_profile"],
        min_samples=min_samples,
    )
