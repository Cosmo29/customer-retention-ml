# Business constants
CUSTOMER_LTV_MONTHS = 12
USD_TO_INR = 83  # Kaggle data is USD, convert to INR

# Retention offers (% of segment LTV - calibrated from pilot data)
RETENTION_PCT_LOW = 0.01     # 1% → ~₹274
RETENTION_PCT_MID = 0.015    # 1.5% → ~₹996
RETENTION_PCT_HIGH = 0.025   # 2.5% → ~₹1,901
OFFER_SUCCESS_RATE = 0.40    # 40% accept retention offers

# Customer segmentation (monthly charges in USD)
SEGMENT_BINS = [0, 50, 80, 200]
SEGMENT_LABELS = ['Low-Value', 'Medium-Value', 'High-Value']

# ML settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
