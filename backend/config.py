# Business constants (based on Indian telecom market analysis)
CUSTOMER_LTV_MONTHS = 12
USD_TO_INR = 83

# Retention offer percentages of segment avg LTV
RETENTION_PCT_LOW = 0.10      # Low-value: 10% of avg LTV
RETENTION_PCT_MID = 0.15      # Mid-value: 15% of avg LTV
RETENTION_PCT_HIGH = 0.20     # High-value: 20% of avg LTV

# Historical acceptance rate from pilot program
OFFER_SUCCESS_RATE = 0.40

# Customer segmentation thresholds (monthly charges in USD)
SEGMENT_BINS = [0, 50, 80, 200]
SEGMENT_LABELS = ['Low-Value', 'Medium-Value', 'High-Value']

# ML settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
