# Business constants (based on Indian telecom market analysis)
CUSTOMER_LTV_MONTHS = 12
USD_TO_INR = 83

# Retention offer costs (₹) - based on customer segment
RETENTION_OFFER_LOW = 300      # Low-value: discount voucher
RETENTION_OFFER_MID = 500      # Mid-value: bill credit + support
RETENTION_OFFER_HIGH = 1500    # High-value: premium perks package

# Historical acceptance rate from pilot program
OFFER_SUCCESS_RATE = 0.40

# Customer segmentation thresholds (monthly charges in USD)
SEGMENT_BINS = [0, 50, 80, 200]
SEGMENT_LABELS = ['Low-Value', 'Medium-Value', 'High-Value']

# ML settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
