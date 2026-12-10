"""Configuration constants for the Cell2Cell customer retention pipeline."""

from pathlib import Path

# Project paths & data defaults
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = "data/cell2celltrain.csv"

# Business constants
CUSTOMER_LTV_MONTHS = 12
USD_TO_INR = 83  # Dataset revenue is in USD; convert to INR for business reporting
GROSS_MARGIN = 0.35  # Assumed telecom gross margin applied for margin-adjusted LTV

# Retention offers (% of segment LTV - calibrated from pilot data)
RETENTION_PCT_LOW = 0.01
RETENTION_PCT_MID = 0.015
RETENTION_PCT_HIGH = 0.02
CONTACT_COST_INR = 100.0
OFFER_SUCCESS_RATE = 0.40  # Conservative proactive default
EMPIRICAL_OFFER_SUCCESS_RATE = 0.5049  # Empirical Cell2Cell customer-level acceptance rate

# Customer segmentation (MonthlyRevenue in USD; open bounds handle negative/high-revenue outliers)
SEGMENT_BINS = [float("-inf"), 50.0, 80.0, float("inf")]
SEGMENT_LABELS = ["Low-Value", "Medium-Value", "High-Value"]
SERVICE_AREA_TOP_N = 20

# Feature matrix exclusions
ID_TARGET_AND_DERIVED_COLUMNS = [
    "CustomerID",
    "Churn",
    "LTV_gross",
    "LTV",
    "customer_segment",
]
RETENTION_LEAKAGE_COLUMNS = [
    "RetentionCalls",
    "RetentionOffersAccepted",
    "MadeCallToRetentionTeam",
    "made_retention_call",
]

# Required raw schema columns for Cell2Cell
REQUIRED_COLUMNS = [
    "CustomerID",
    "Churn",
    "MonthlyRevenue",
    "MonthlyMinutes",
    "TotalRecurringCharge",
    "CustomerCareCalls",
    "DroppedCalls",
    "BlockedCalls",
    "DroppedBlockedCalls",
    "MonthsInService",
    "CurrentEquipmentDays",
    "HandsetPrice",
    "ServiceArea",
    "RetentionCalls",
    "RetentionOffersAccepted",
    "MadeCallToRetentionTeam",
]

VALID_CHURN_VALUES = {"Yes", "No"}

# ML & training pipeline settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_OPTUNA_TRIALS = 18
OPTUNA_CV_SPLITS = 5
CALIBRATION_CV_SPLITS = 5
DEFAULT_TOPK_FRACTIONS = (0.10, 0.20, 0.30, 0.50, 1.0)
RECOMMENDED_TOPK = 0.30
DRIFT_N_BINS = 10
