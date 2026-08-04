# Data loading and preprocessing
# Using the Telco Customer Churn dataset from IBM/Kaggle

from pathlib import Path
from typing import Dict, Union
import numpy as np
import pandas as pd

# business parameters - imported from config
from config import (
    CUSTOMER_LTV_MONTHS,
    OFFER_SUCCESS_RATE,
    RETENTION_PCT_LOW,
    RETENTION_PCT_MID,
    RETENTION_PCT_HIGH,
    SEGMENT_BINS,
    SEGMENT_LABELS,
    USD_TO_INR,
)

ACQUISITION_COST: int = 2000       # cost to get a new customer (Rs)


def load_data(data_path: Union[str, Path] = 'data/Telco-Customer-Churn.csv') -> pd.DataFrame:
    """Load the raw customer data from CSV file."""
    return pd.read_csv(data_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw customer data by handling blanks and mapping target variables."""
    df = df.copy()

    # TotalCharges has blank strings instead of NaN for new customers
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    # convert target to 0/1
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # SeniorCitizen is already 0/1 but need it as Yes/No for one-hot encoding
    df['SeniorCitizen'] = df['SeniorCitizen'].map({1: 'Yes', 0: 'No'})

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer business-relevant features (LTV, segments, risk markers) for model training and inference."""
    df = df.copy()

    # convert USD to INR since the Kaggle data has dollar amounts
    df['LTV'] = df['MonthlyCharges'] * CUSTOMER_LTV_MONTHS * USD_TO_INR
    df['revenue_per_month'] = (df['TotalCharges'] * USD_TO_INR) / (df['tenure'] + 1)
    df['is_new_customer'] = (df['tenure'] < 6).astype(int)
    df['is_monthly_contract'] = (df['Contract'] == 'Month-to-month').astype(int)

    # high_risk_combo: month-to-month, low tenure, electronic check
    df['high_risk_combo'] = (
        (df['Contract'] == 'Month-to-month') &
        (df['tenure'] < 12) &
        (df['PaymentMethod'] == 'Electronic check')
    ).astype(int)

    # segment customers by monthly charges
    df['customer_segment'] = pd.cut(
        df['MonthlyCharges'],
        bins=SEGMENT_BINS,
        labels=SEGMENT_LABELS
    )

    return df


def get_customer_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate customer counts, monthly charges, LTV, and churn rates by segment."""
    segment_stats = df.groupby('customer_segment').agg({
        'customerID': 'count',
        'MonthlyCharges': 'mean',
        'LTV': 'mean',
        'Churn': 'mean'
    }).round(2)

    segment_stats.columns = ['Count', 'Avg Monthly Charges', 'Avg LTV', 'Churn Rate']
    return segment_stats


def calculate_churn_rate(df: pd.DataFrame) -> Dict[str, Union[int, float]]:
    """Compute overall churn rates and counts from the customer dataset."""
    total = len(df)
    churned = df['Churn'].sum()
    churn_rate = churned / total

    return {
        'total_customers': total,
        'churned_customers': int(churned),
        'retained_customers': int(total - churned),
        'churn_rate': churn_rate
    }


def print_data_summary(df: pd.DataFrame) -> None:
    """Print simple summary stats to the console."""
    print(f"Dataset shape: {df.shape}")
    print(f"\nChurn distribution:")
    print(df['Churn'].value_counts())
    print(f"\nChurn rate: {df['Churn'].mean():.2%}")
    print(f"\nMissing values:")
    print(df.isnull().sum().sum())


def calculate_retention_offers(df: pd.DataFrame) -> Dict[str, float]:
    """Calculate segment-specific retention offer costs based on a percentage of their average LTV."""
    avg_ltv = df.groupby('customer_segment', observed=False)['LTV'].mean()
    return {
        'Low-Value': float(round(avg_ltv.get('Low-Value', 0.0) * RETENTION_PCT_LOW)),
        'Medium-Value': float(round(avg_ltv.get('Medium-Value', 0.0) * RETENTION_PCT_MID)),
        'High-Value': float(round(avg_ltv.get('High-Value', 0.0) * RETENTION_PCT_HIGH))
    }
