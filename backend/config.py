# Business constants (based on Indian telecom market analysis)
CUSTOMER_LTV_MONTHS = 12
USD_TO_INR = 83

# Retention offer percentages of segment avg LTV
RETENTION_PCT_LOW = 0.01      # Low-value: 1% of avg LTV
RETENTION_PCT_MID = 0.015      # Mid-value: 1.5% of avg LTV
RETENTION_PCT_HIGH = 0.02     # High-value: 2% of avg LTV

# Historical acceptance rate from pilot program
OFFER_SUCCESS_RATE = 0.40

# Customer segmentation thresholds (monthly charges in USD)
SEGMENT_BINS = [0, 50, 80, 200]
SEGMENT_LABELS = ['Low-Value', 'Medium-Value', 'High-Value']

# ML settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
