"""FastAPI service for dual-mode Cell2Cell churn prediction, fast SHAP, A/B holdout, and drift monitoring."""

from __future__ import annotations

import logging
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import (
    CURRENCY_CODE,
    LOW_COST_CHECKIN_USD,
    MIN_EXPECTED_ROI,
    PAID_OFFER_LOWER_PROB,
    PERSUADABLE_LOWER_PROB,
    PERSUADABLE_UPPER_PROB,
    RECOMMENDED_TOPK,
)
from backend.core.data_loader import prepare_inference_df
from backend.models.classifier import explain_single_prediction, warm_shap_explainers
from backend.monitoring.drift import compute_drift_report
from backend.utils.business_metrics import (
    assign_treatment_group,
    calculate_customer_roi,
    classify_outreach_tier,
    classify_uplift_quadrant,
    get_retention_strategy,
)
from backend.utils.store import DEFAULT_DB_PATH, DEFAULT_MODEL_VERSION, PredictionStore

MODEL_PATH = ROOT_DIR / "artifacts" / "churn_model.joblib"
MODEL_VERSION = DEFAULT_MODEL_VERSION
VALID_MODES = ("proactive", "reactive")
DEFAULT_ALLOWED_ORIGINS = (
    "http://localhost:8501,http://127.0.0.1:8501,"
    "http://localhost:8000,http://127.0.0.1:8000"
)

_bundle_cache: dict[str, Any] | None = None
_store_cache: dict[str, PredictionStore] = {}


def _get_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or [o.strip() for o in DEFAULT_ALLOWED_ORIGINS.split(",")]


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce optional X-API-Key authentication when RETENTION_API_KEY env var is set."""
    expected_key = os.getenv("RETENTION_API_KEY", "").strip()
    if not expected_key:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key.")


def get_model_bundle() -> dict[str, Any]:
    """Load, cache, and pre-warm fold-0 SHAP explainers for the dual-mode model bundle."""
    global _bundle_cache
    if _bundle_cache is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Trained model artifact not found. Run scripts/train.py first.",
            )
        loaded = joblib.load(MODEL_PATH)
        warmed = warm_shap_explainers(loaded, max_folds=1)
        logger.info("Loaded model bundle and warmed %d fold-0 SHAP explainers.", warmed)
        _bundle_cache = loaded
    return _bundle_cache


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load model bundle and warm SHAP explainers at FastAPI startup when artifact exists."""
    if MODEL_PATH.exists():
        try:
            get_model_bundle()
        except Exception:
            logger.exception("Failed to warm model bundle during startup.")
    yield


app = FastAPI(title="Cell2Cell Customer Retention API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_recommended_cutoff(mode_bundle: dict[str, Any]) -> float:
    """Resolve Top-30% probability cutoff from training summary, with optimal_threshold fallback."""
    recommended_k = float(mode_bundle.get("recommended_topk", RECOMMENDED_TOPK))
    for row in mode_bundle.get("topk_test_summary", []):
        if abs(float(row.get("k_fraction", -1.0)) - recommended_k) < 1e-6:
            return float(row["cutoff_probability"])
    return float(mode_bundle.get("optimal_threshold", 0.35))


def get_mode_bundle(bundle: dict[str, Any], mode: str = "proactive") -> dict[str, Any]:
    """Extract proactive or reactive sub-bundle with validated economics and cutoff."""
    norm_mode = str(mode).strip().lower()
    if norm_mode not in VALID_MODES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid mode '{mode}'. Must be one of {VALID_MODES}.",
        )
    modes = bundle.get("modes")
    if isinstance(modes, dict) and norm_mode in modes:
        sub = dict(modes[norm_mode])
    elif norm_mode == "proactive":
        sub = dict(bundle)
    else:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact does not contain '{norm_mode}' mode. Re-run scripts/train.py.",
        )

    sub["mode"] = norm_mode
    sub["recommended_cutoff"] = get_recommended_cutoff(sub)
    return sub


def get_store() -> PredictionStore:
    """Return PredictionStore keyed by current PREDICTIONS_DB_PATH env var."""
    db_path = os.getenv("PREDICTIONS_DB_PATH") or str(DEFAULT_DB_PATH)
    if db_path not in _store_cache:
        _store_cache[db_path] = PredictionStore(db_path=db_path)
    return _store_cache[db_path]


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="allow")

    CustomerID: str | int = "API_USER"
    mode: Literal["proactive", "reactive"] = "proactive"
    holdout_rate: float = Field(0.0, ge=0.0, le=0.5)
    min_roi: float = Field(MIN_EXPECTED_ROI, ge=0.0)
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
    RetentionCalls: int = Field(0, ge=0)
    RetentionOffersAccepted: int = Field(0, ge=0)
    MadeCallToRetentionTeam: str = "No"


class BatchPredictRequest(BaseModel):
    customers: list[CustomerFeatures]
    mode: Literal["proactive", "reactive"] = "proactive"
    targeting_mode: Literal["persuadables", "topk"] = "persuadables"
    top_k: float = Field(RECOMMENDED_TOPK, gt=0.0, le=1.0)
    max_targets: int | None = Field(None, ge=1)
    holdout_rate: float = Field(0.0, ge=0.0, le=0.5)
    min_roi: float = Field(MIN_EXPECTED_ROI, ge=0.0)


class OutcomeRequest(BaseModel):
    prediction_id: int | None = None
    customer_id: str | None = None
    actual_churn: int = Field(..., ge=0, le=1)
    offer_sent: bool | None = None
    offer_accepted: bool | None = None


@app.get("/")
def health_check() -> dict[str, Any]:
    """Public health check endpoint reporting dual-mode readiness and USD configuration."""
    model_loaded = MODEL_PATH.exists()
    cutoffs: dict[str, float] = {}
    available_modes: list[str] = []
    if model_loaded:
        bundle = get_model_bundle()
        for m in VALID_MODES:
            if isinstance(bundle.get("modes"), dict) and m in bundle["modes"]:
                available_modes.append(m)
                cutoffs[m] = get_recommended_cutoff(bundle["modes"][m])
        if not available_modes:
            available_modes = ["proactive"]
            cutoffs["proactive"] = get_recommended_cutoff(bundle)
    return {
        "status": "running",
        "model_loaded": model_loaded,
        "model_version": MODEL_VERSION,
        "currency": CURRENCY_CODE,
        "default_mode": "proactive",
        "available_modes": available_modes,
        "recommended_cutoffs": cutoffs,
    }


@app.get("/model/info")
def model_info(mode: Literal["proactive", "reactive"] = Query("proactive")) -> dict[str, Any]:
    """Return mode-specific model metadata, test metrics, Top-K & Persuadables summaries, and SHAP drivers."""
    bundle = get_model_bundle()
    mode_bundle = get_mode_bundle(bundle, mode=mode)
    return {
        "model_version": MODEL_VERSION,
        "model_name": mode_bundle.get("model_name", "BlendedGBDT"),
        "currency": CURRENCY_CODE,
        "mode": mode_bundle["mode"],
        "calibration_method": mode_bundle["calibration_method"],
        "include_retention_features": bool(mode_bundle["include_retention_features"]),
        "contact_cost_usd": float(mode_bundle["contact_cost_usd"]),
        "success_rate": float(mode_bundle["success_rate"]),
        "recommended_topk": float(mode_bundle.get("recommended_topk", RECOMMENDED_TOPK)),
        "recommended_cutoff": float(mode_bundle["recommended_cutoff"]),
        "test_metrics": mode_bundle["test_metrics"],
        "topk_test_summary": mode_bundle["topk_test_summary"],
        "persuadables_test_summary": mode_bundle.get("persuadables_test_summary", []),
        "shap_top_features": mode_bundle["shap_top_features"],
    }


@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict_churn(customer: CustomerFeatures) -> dict[str, Any]:
    """Score a single customer in proactive or reactive mode, explain via fast SHAP, and log USD metrics."""
    t0 = time.perf_counter()
    bundle = get_model_bundle()
    mode_bundle = get_mode_bundle(bundle, mode=customer.mode)
    store = get_store()

    payload = customer.model_dump(exclude={"mode", "holdout_rate", "min_roi"})
    feature_columns = mode_bundle["feature_columns"]
    cutoff = float(mode_bundle["recommended_cutoff"])
    contact_cost_usd = float(mode_bundle["contact_cost_usd"])
    success_rate = float(mode_bundle["success_rate"])

    try:
        X_inf = prepare_inference_df([payload], feature_columns)
        X_proc = mode_bundle["preprocessor"].transform(X_inf)
        churn_prob = float(mode_bundle["model"].predict_proba(X_proc)[0, 1])
        shap_drivers = explain_single_prediction(mode_bundle, X_inf, top_n=5, fast_single_fold=True)
    except Exception as exc:
        logger.exception("Single prediction failure")
        raise HTTPException(status_code=400, detail=f"Inference error: {exc}") from exc

    will_churn = bool(churn_prob >= cutoff)
    strategy = get_retention_strategy(
        monthly_revenue=float(customer.MonthlyRevenue),
        churn_prob=churn_prob,
        tenure=float(customer.MonthsInService),
        mode=customer.mode,
        threshold=cutoff,
        contact_cost=contact_cost_usd,
        success_rate=success_rate,
        min_roi=float(customer.min_roi),
    )

    outreach_tier = str(strategy["outreach_tier"])
    if outreach_tier in {"PAID_RETENTION_OFFER", "LOW_COST_CHECKIN"}:
        treatment_group = (
            assign_treatment_group(customer.CustomerID, holdout_rate=float(customer.holdout_rate))
            if float(customer.holdout_rate) > 0.0
            else "TREATMENT"
        )
    else:
        treatment_group = "NONE"

    if treatment_group == "CONTROL_NO_OFFER" or outreach_tier in {"NO_OFFER", "ESCALATED_REVIEW"}:
        intervention_cost_usd = 0.0
        expected_net_profit_usd = 0.0
        expected_roi = 0.0
    elif outreach_tier == "LOW_COST_CHECKIN":
        intervention_cost_usd = float(LOW_COST_CHECKIN_USD)
        checkin_save_rate = min(success_rate, 0.05)
        expected_net_profit_usd = (churn_prob * checkin_save_rate * float(strategy["ltv_usd"])) - intervention_cost_usd
        expected_roi = expected_net_profit_usd / intervention_cost_usd if intervention_cost_usd > 0 else 0.0
    else:
        intervention_cost_usd = float(strategy["retention_cost_usd"])
        expected_net_profit_usd = float(strategy["prob_weighted_net_profit_usd"])
        expected_roi = float(strategy["prob_weighted_roi"])

    latency_ms = (time.perf_counter() - t0) * 1000.0

    logged_payload = {**payload, **X_inf.iloc[0].to_dict()}
    prediction_id = store.log_prediction(
        customer_id=str(customer.CustomerID),
        payload=logged_payload,
        churn_prob=churn_prob,
        will_churn=will_churn,
        risk_level=strategy["risk_level"],
        recommended_cutoff=cutoff,
        ltv_usd=strategy["ltv_usd"],
        intervention_cost_usd=intervention_cost_usd,
        expected_roi=expected_roi,
        latency_ms=latency_ms,
        mode=customer.mode,
        uplift_segment=strategy["uplift_segment"],
        treatment_group=treatment_group,
        model_version=MODEL_VERSION,
    )

    return {
        "prediction_id": prediction_id,
        "customer_id": str(customer.CustomerID),
        "mode": customer.mode,
        "currency": CURRENCY_CODE,
        "churn_probability": churn_prob,
        "will_churn": will_churn,
        "recommended_cutoff": cutoff,
        "risk_level": strategy["risk_level"],
        "uplift_segment": strategy["uplift_segment"],
        "outreach_tier": outreach_tier,
        "treatment_group": treatment_group,
        "segment": strategy["segment"],
        "shap_top_drivers": shap_drivers,
        "ltv_usd": strategy["ltv_usd"],
        "ltv_gross_usd": strategy["ltv_gross_usd"],
        "intervention_cost_usd": intervention_cost_usd,
        "expected_net_profit_usd": expected_net_profit_usd,
        "expected_roi": expected_roi,
        "prob_weighted_net_profit_usd": float(strategy["prob_weighted_net_profit_usd"]),
        "prob_weighted_roi": float(strategy["prob_weighted_roi"]),
        "recommended_actions": strategy["recommended_actions"],
        "latency_ms": latency_ms,
    }


@app.post("/predict/batch", dependencies=[Depends(verify_api_key)])
def predict_batch(request: BatchPredictRequest) -> dict[str, Any]:
    """Score a batch of customers vectorized with optional capacity cap & deterministic A/B holdout."""
    if not request.customers:
        raise HTTPException(status_code=400, detail="Customer list must not be empty.")

    t0 = time.perf_counter()
    bundle = get_model_bundle()
    mode_bundle = get_mode_bundle(bundle, mode=request.mode)
    store = get_store()

    raw_records = [c.model_dump(exclude={"mode", "holdout_rate", "min_roi"}) for c in request.customers]
    feature_columns = mode_bundle["feature_columns"]
    contact_cost_usd = float(mode_bundle["contact_cost_usd"])
    success_rate = float(mode_bundle["success_rate"])

    try:
        X_inf = prepare_inference_df(raw_records, feature_columns)
        X_proc = mode_bundle["preprocessor"].transform(X_inf)
        probs = mode_bundle["model"].predict_proba(X_proc)[:, 1]
    except Exception as exc:
        logger.exception("Batch prediction failure")
        raise HTTPException(status_code=400, detail=f"Batch inference error: {exc}") from exc

    n_customers = len(raw_records)
    order = np.argsort(-probs, kind="mergesort")
    rank_map = {int(idx): rank + 1 for rank, idx in enumerate(order)}

    roi_infos = []
    expected_nets = np.zeros(n_customers, dtype=float)
    prob_weighted_rois = np.zeros(n_customers, dtype=float)
    outreach_tiers: list[str] = []
    min_roi = float(request.min_roi)

    for idx, raw in enumerate(raw_records):
        rev = float(raw.get("MonthlyRevenue") or 0.0)
        tenure = raw.get("MonthsInService")
        info = calculate_customer_roi(
            monthly_revenue=rev,
            tenure=float(tenure) if tenure is not None else None,
            contact_cost=contact_cost_usd,
            success_rate=success_rate,
        )
        roi_infos.append(info)
        net_i = (float(probs[idx]) * info["ltv_usd"] * success_rate) - info["retention_cost_usd"]
        expected_nets[idx] = net_i
        roi_i = net_i / info["retention_cost_usd"] if info["retention_cost_usd"] > 0 else 0.0
        prob_weighted_rois[idx] = roi_i
        outreach_tiers.append(classify_outreach_tier(float(probs[idx]), roi_i, min_roi=min_roi))

    if request.targeting_mode == "persuadables":
        eligible = [
            idx
            for idx in range(n_customers)
            if outreach_tiers[idx] == "PAID_RETENTION_OFFER" and expected_nets[idx] > 0.0
        ]
        # Rank eligible Paid-Tier Persuadables by expected net profit descending for capacity constraint
        eligible.sort(key=lambda idx: expected_nets[idx], reverse=True)
        if request.max_targets is not None:
            eligible = eligible[: int(request.max_targets)]
        selected_indices = set(eligible)
        batch_cutoff = float(PAID_OFFER_LOWER_PROB)
    else:
        n_target = min(n_customers, max(1, int(round(float(request.top_k) * n_customers))))
        selected_indices = {int(i) for i in order[:n_target]}
        batch_cutoff = float(probs[order[n_target - 1]])

    total_latency_ms = (time.perf_counter() - t0) * 1000.0
    per_row_latency_ms = total_latency_ms / float(n_customers)

    results: list[dict[str, Any]] = []
    store_records: list[dict[str, Any]] = []
    total_investment_usd = 0.0
    blanket_investment_usd = 0.0
    expected_gross_saved_usd = 0.0
    control_holdout_count = 0
    targeted_count = 0
    uplift_counts = {"SURE_THING": 0, "PERSUADABLE": 0, "LOST_CAUSE": 0}
    outreach_tier_counts = {
        "NO_OFFER": 0,
        "LOW_COST_CHECKIN": 0,
        "PAID_RETENTION_OFFER": 0,
        "ESCALATED_REVIEW": 0,
    }

    for idx, raw in enumerate(raw_records):
        prob = float(probs[idx])
        roi_info = roi_infos[idx]
        uplift_seg = classify_uplift_quadrant(prob)
        outreach_tier = outreach_tiers[idx]
        uplift_counts[uplift_seg] += 1
        outreach_tier_counts[outreach_tier] += 1
        customer_id = str(raw.get("CustomerID", f"BATCH_{idx}"))

        if idx in selected_indices:
            treatment_group = (
                assign_treatment_group(customer_id, holdout_rate=float(request.holdout_rate))
                if float(request.holdout_rate) > 0.0
                else "TREATMENT"
            )
        else:
            treatment_group = "NONE"

        is_treated = treatment_group == "TREATMENT"
        if treatment_group == "CONTROL_NO_OFFER":
            control_holdout_count += 1
            cost_usd = 0.0
            expected_net_i = 0.0
            expected_roi_i = 0.0
        else:
            cost_usd = float(roi_info["retention_cost_usd"])
            expected_net_i = float(expected_nets[idx])
            expected_roi_i = float(prob_weighted_rois[idx])

        risk_level = (
            "HIGH" if prob >= PERSUADABLE_UPPER_PROB else ("MEDIUM" if prob >= PERSUADABLE_LOWER_PROB else "LOW")
        )
        expected_saved_i = prob * roi_info["ltv_usd"] * success_rate
        blanket_investment_usd += float(roi_info["retention_cost_usd"])

        if is_treated:
            targeted_count += 1
            total_investment_usd += cost_usd
            expected_gross_saved_usd += expected_saved_i

        item = {
            "customer_id": customer_id,
            "rank": rank_map[idx],
            "churn_probability": prob,
            "will_churn": is_treated,
            "risk_level": risk_level,
            "uplift_segment": uplift_seg,
            "outreach_tier": outreach_tier,
            "treatment_group": treatment_group,
            "segment": roi_info["segment"],
            "ltv_usd": roi_info["ltv_usd"],
            "intervention_cost_usd": cost_usd,
            "expected_net_profit_usd": expected_net_i,
            "expected_roi": expected_roi_i,
        }
        results.append(item)

        logged_payload = {**raw, **X_inf.iloc[idx].to_dict()}
        store_records.append(
            {
                "customer_id": customer_id,
                "mode": request.mode,
                "payload": logged_payload,
                "churn_prob": prob,
                "will_churn": is_treated,
                "risk_level": risk_level,
                "uplift_segment": uplift_seg,
                "treatment_group": treatment_group,
                "recommended_cutoff": batch_cutoff,
                "ltv_usd": roi_info["ltv_usd"],
                "intervention_cost_usd": cost_usd,
                "expected_roi": expected_roi_i,
                "latency_ms": per_row_latency_ms,
                "model_version": MODEL_VERSION,
            }
        )

    inserted_ids = store.log_batch_predictions(store_records)
    for item, pid in zip(results, inserted_ids):
        item["prediction_id"] = pid

    results.sort(key=lambda r: r["rank"])
    expected_net_profit_usd = expected_gross_saved_usd - total_investment_usd
    expected_roi = expected_net_profit_usd / total_investment_usd if total_investment_usd > 0 else 0.0

    return {
        "mode": request.mode,
        "targeting_mode": request.targeting_mode,
        "currency": CURRENCY_CODE,
        "results": results,
        "campaign_summary": {
            "total_customers": n_customers,
            "targeted_count": targeted_count,
            "control_holdout_count": control_holdout_count,
            "max_targets": request.max_targets,
            "holdout_rate": float(request.holdout_rate),
            "min_roi": min_roi,
            "cutoff_probability": batch_cutoff,
            "top_k": float(request.top_k) if request.targeting_mode == "topk" else None,
            "total_investment_usd": float(total_investment_usd),
            "blanket_investment_usd": float(blanket_investment_usd),
            "spend_saved_vs_blanket_usd": float(blanket_investment_usd - total_investment_usd),
            "expected_gross_saved_usd": float(expected_gross_saved_usd),
            "expected_net_profit_usd": float(expected_net_profit_usd),
            "expected_roi": float(expected_roi),
            "sure_things_count": uplift_counts["SURE_THING"],
            "persuadables_count": uplift_counts["PERSUADABLE"],
            "lost_causes_count": uplift_counts["LOST_CAUSE"],
            "outreach_tier_counts": outreach_tier_counts,
            "latency_ms": float(total_latency_ms),
        },
    }


@app.post("/outcomes", dependencies=[Depends(verify_api_key)])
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


@app.get("/metrics", dependencies=[Depends(verify_api_key)])
def get_metrics(mode: Literal["proactive", "reactive"] | None = Query(None)) -> dict[str, Any]:
    """Return SQLite operational, USD business, uplift, and delayed-outcome metrics."""
    return get_store().get_metrics_summary(mode=mode)


@app.get("/monitoring/drift", dependencies=[Depends(verify_api_key)])
def get_drift_report(
    mode: Literal["proactive", "reactive"] = Query("proactive"),
    limit: int = Query(500, ge=1, le=5000),
    min_samples: int = Query(20, ge=5, le=500),
) -> dict[str, Any]:
    """Compute mode-aware feature, prediction, and delayed-outcome drift against training baseline."""
    bundle = get_model_bundle()
    mode_bundle = get_mode_bundle(bundle, mode=mode)
    records = get_store().get_recent_predictions(limit=limit, mode=mode)
    return compute_drift_report(
        records=records,
        reference_profile=mode_bundle["reference_profile"],
        min_samples=min_samples,
        mode=mode,
    )
