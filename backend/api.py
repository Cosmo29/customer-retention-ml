# FastAPI backend for my churn prediction project
# Built this to serve the ML model as an API instead of only using Streamlit

import sys, logging
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# had to do this so python can find my backend modules when running uvicorn from project root
sys.path.insert(0, str(Path(__file__).parent))

from models.classifier import preprocess_features
from utils.business_metrics import get_retention_strategy
from core.data_loader import engineer_features
from config import CUSTOMER_LTV_MONTHS, USD_TO_INR

# simple counters to track how many predictions we've made
# TODO: replace with proper database logging later
prediction_count = 0
high_risk_count = 0

app = FastAPI(title="Customer Retention API")

# allowing all origins for now since its just a college project
# TODO: add rate limiting later
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = Path(__file__).parent.parent / "artifacts" / "churn_model.joblib"

# load model once at startup so we dont reload it every request
model_bundle = None
if MODEL_PATH.exists():
    model_bundle = joblib.load(MODEL_PATH)
    # print(f"DEBUG: loaded model with keys: {list(model_bundle.keys())}")


class CustomerData(BaseModel):
    customerID: str = "API_USER"
    gender: str
    SeniorCitizen: str
    Partner: str
    Dependents: str
    tenure: int = Field(..., ge=0, le=100, description="Months with company")
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(..., gt=0, le=10000)
    TotalCharges: float = Field(..., ge=0)
    Churn: int = 0

    class Config:
        json_schema_extra = {
            "example": {
                "customerID": "CUST001",
                "gender": "Male",
                "SeniorCitizen": "No",
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 70.0,
                "TotalCharges": 840.0,
                "Churn": 0
            }
        }


class PredictionResponse(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_level: str
    recommended_action: list[str]
    customer_ltv: float
    retention_cost: float


@app.get("/")
def health_check():
    return {"status": "running"}


@app.get("/model/info")
def model_info():
    if not model_bundle:
        raise HTTPException(status_code=503, detail="Model not found. Run train.py first")
    metrics = model_bundle['metrics']
    return {
        "model_name": model_bundle['model_name'],
        "accuracy": metrics['accuracy'],
        "recall": metrics['recall'],
        "auc_roc": metrics['auc_roc'],
        "threshold": model_bundle['threshold']
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerData) -> PredictionResponse:
    global prediction_count, high_risk_count
    logger.info(f"Prediction request for customer {customer.customerID}")

    if not model_bundle:
        raise HTTPException(status_code=503, detail="Model not found. Run train.py first")

    input_data = customer.model_dump()
    df_input = pd.DataFrame([input_data])

    # feature engineering - need to match what we did in training otherwise predictions are garbage
    df_input = engineer_features(df_input)

    scaler = model_bundle['scaler']
    feat_names = model_bundle['feature_names']

    try:
        X_input, _ = preprocess_features(df_input, fit_scaler=False, scaler=scaler)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Preprocessing error: {str(e)}")

    # fill missing columns with 0 - happens when test data doesn't have all the one-hot categories
    for col in feat_names:
        if col not in X_input.columns:
            X_input[col] = 0
    X_input = X_input[feat_names]

    # get prediction
    churn_prob = model_bundle['model'].predict_proba(X_input)[0, 1]
    # using optimized threshold because missing a churner costs much more than a wasted offer
    will_churn = bool(churn_prob >= model_bundle['threshold'])

    prediction_count += 1
    if will_churn:
        high_risk_count += 1

    retention_offers = model_bundle.get('retention_offers')
    strategy = get_retention_strategy(
        customer.MonthlyCharges, 
        float(churn_prob), 
        customer.tenure, 
        retention_offers=retention_offers,
        threshold=model_bundle['threshold']
    )
    # recalculate ltv here too for the response (strategy already has it but being explicit)
    cust_ltv = customer.MonthlyCharges * USD_TO_INR * CUSTOMER_LTV_MONTHS

    logger.info(f"Predicted churn_prob={churn_prob:.3f}, will_churn={will_churn}")

    pred_result = PredictionResponse(
        churn_probability=float(churn_prob),
        will_churn=will_churn,
        risk_level=strategy['risk_level'],
        recommended_action=strategy['recommended_actions'],
        customer_ltv=cust_ltv,
        retention_cost=strategy['retention_cost']
    )
    return pred_result


@app.get("/metrics")
def get_metrics():
    return {
        "total_predictions": prediction_count,
        "high_risk_flagged": high_risk_count,
        "flag_rate": high_risk_count / prediction_count if prediction_count > 0 else 0
    }
