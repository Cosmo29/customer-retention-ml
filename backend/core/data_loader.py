"""Data loading and preprocessing for churn prediction."""

import pandas as pd
from config import (
    CUSTOMER_LTV_MONTHS,
    RETENTION_PCT_LOW,
    RETENTION_PCT_MID,
    RETENTION_PCT_HIGH,
    SEGMENT_BINS,
    SEGMENT_LABELS,
    USD_TO_INR,
)


def load_data(data_path='data/Telco-Customer-Churn.csv'):
    """Load Telco churn dataset."""
    return pd.read_csv(data_path)


def clean_data(df):
    """Clean and preprocess raw data."""
    df = df.copy()

    # TotalCharges has blank strings for new customers
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    df['SeniorCitizen'] = df['SeniorCitizen'].map({1: 'Yes', 0: 'No'})

    return df


def engineer_features(df):
    """Add business features for churn prediction."""
    df = df.copy()

    # Convert USD to INR (Kaggle data is in dollars)
    df['LTV'] = df['MonthlyCharges'] * CUSTOMER_LTV_MONTHS * USD_TO_INR
    df['revenue_per_month'] = (df['TotalCharges'] * USD_TO_INR) / (df['tenure'] + 1)
    df['is_new_customer'] = (df['tenure'] < 6).astype(int)
    df['is_monthly_contract'] = (df['Contract'] == 'Month-to-month').astype(int)

    # High-risk combination (from feature ablation study)
    df['high_risk_combo'] = (
        (df['Contract'] == 'Month-to-month') &
        (df['tenure'] < 12) &
        (df['PaymentMethod'] == 'Electronic check')
    ).astype(int)

    df['customer_segment'] = pd.cut(
        df['MonthlyCharges'],
        bins=SEGMENT_BINS,
        labels=SEGMENT_LABELS
    )

    return df


def get_customer_segments(df):
    """Calculate customer segment distribution."""
    segment_stats = df.groupby('customer_segment').agg({
        'customerID': 'count',
        'MonthlyCharges': 'mean',
        'LTV': 'mean',
        'Churn': 'mean'
    }).round(2)

    segment_stats.columns = ['Count', 'Avg Monthly Charges', 'Avg LTV', 'Churn Rate']
    return segment_stats


def calculate_churn_rate(df):
    """Calculate overall churn statistics."""
    total = len(df)
    churned = df['Churn'].sum()

    return {
        'total_customers': total,
        'churned_customers': int(churned),
        'retained_customers': int(total - churned),
        'churn_rate': churned / total
    }


def print_data_summary(df):
    """Print dataset summary."""
    print(f"Dataset shape: {df.shape}")
    print(f"\nChurn distribution:")
    print(df['Churn'].value_counts())
    print(f"\nChurn rate: {df['Churn'].mean():.2%}")
    print(f"\nMissing values:")
    print(df.isnull().sum().sum())


def calculate_retention_offers(df):
    """Calculate retention offers as % of segment LTV."""
    avg_ltv = df.groupby('customer_segment', observed=False)['LTV'].mean()

    return {
        'Low-Value': round(avg_ltv['Low-Value'] * RETENTION_PCT_LOW),
        'Medium-Value': round(avg_ltv['Medium-Value'] * RETENTION_PCT_MID),
        'High-Value': round(avg_ltv['High-Value'] * RETENTION_PCT_HIGH)
    }
