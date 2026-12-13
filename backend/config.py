"""Configuration constants for the Cell2Cell customer retention pipeline (USD economics)."""

from pathlib import Path

# Project paths & data defaults
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = "data/cell2celltrain.csv"

# Currency & customer lifetime value (Cell2Cell revenue is in USD)
CURRENCY_SYMBOL = "$"
CURRENCY_CODE = "USD"
CUSTOMER_LTV_MONTHS = 12
GROSS_MARGIN = 0.50  # Industry median telecom service gross margin

# Realistic US telecom retention offer tiers (% of 12-month margin-adjusted LTV)
RETENTION_PCT_LOW = 0.03
RETENTION_PCT_MID = 0.04
RETENTION_PCT_HIGH = 0.05

# Mode-specific outreach & save-rate economics (USD)
CONTACT_COST_USD = 2.0  # Proactive outbound campaign contact cost
REACTIVE_CONTACT_COST_USD = 5.0  # Inbound retention desk agent call cost
PROACTIVE_OFFER_SUCCESS_RATE = 0.25  # 25% proactive outbound save rate
REACTIVE_OFFER_SUCCESS_RATE = 0.35  # 35% inbound save-desk acceptance/save rate
OFFER_SUCCESS_RATE = PROACTIVE_OFFER_SUCCESS_RATE  # Conservative proactive default
EMPIRICAL_OFFER_SUCCESS_RATE = 0.5049  # Historical Cell2Cell retention-call acceptance rate

# Persuadables-band uplift targeting & two-tier outreach thresholds
PERSUADABLE_LOWER_PROB = 0.30
PERSUADABLE_UPPER_PROB = 0.75
PAID_OFFER_LOWER_PROB = 0.40
MIN_EXPECTED_ROI = 1.0
LOW_COST_CHECKIN_USD = 0.25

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
    "ltv_gross_usd",
    "ltv_usd",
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
N_OPTUNA_TRIALS = 20
N_OPTUNA_TRIALS_XGB = N_OPTUNA_TRIALS
N_OPTUNA_TRIALS_LGB = 15
N_OPTUNA_TRIALS_CAT = 10
OPTUNA_CV_SPLITS = 5
CALIBRATION_CV_SPLITS = 5
TARGET_ENCODER_CV_SPLITS = 5
DEFAULT_TOPK_FRACTIONS = (0.10, 0.20, 0.30, 0.50, 1.0)
RECOMMENDED_TOPK = 0.30
DRIFT_N_BINS = 10
