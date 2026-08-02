"""Data loading and preprocessing for churn prediction."""

import pandas as pd
import numpy as np
from pathlib import Path

# Business parameters (used for ROI calculations)
CUSTOMER_LTV_MULTIPLIER = 12  # Annual value (months)
ACQUISITION_COST = 2000       # Cost to acquire new customer (₹)
RETENTION_COST_LOW = 300      # Retention offer for low-value customers
RETENTION_COST_MEDIUM = 500   # Retention offer for medium-value customers
RETENTION_COST_HIGH = 1500    # Retention offer for high-value customers
OFFER_SUCCESS_RATE = 0.40     # 40% of customers accept retention offer


def load_data(data_path='data/Telco-Customer-Churn.csv'):
    """Load Telco churn dataset."""
    df = pd.read_csv(data_path)
    return df


def clean_data(df):
    """Clean and preprocess raw data."""
    df = df.copy()

    # TotalCharges has some spaces (should be numeric)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # Fill missing TotalCharges with median
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    # Convert Churn to binary
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Convert SeniorCitizen to Yes/No for consistency
    df['SeniorCitizen'] = df['SeniorCitizen'].map({1: 'Yes', 0: 'No'})

    return df


def engineer_features(df):
    """Add business-relevant features."""
    df = df.copy()

    # Business features
    df['LTV'] = df['MonthlyCharges'] * CUSTOMER_LTV_MULTIPLIER  # Annual lifetime value
    df['revenue_per_month'] = df['TotalCharges'] / (df['tenure'] + 1)  # Avoid div by 0
    df['is_new_customer'] = (df['tenure'] < 6).astype(int)
    df['is_monthly_contract'] = (df['Contract'] == 'Month-to-month').astype(int)

    # Customer value segments
    df['customer_segment'] = pd.cut(
        df['MonthlyCharges'],
        bins=[0, 50, 80, 200],
        labels=['Low-Value', 'Medium-Value', 'High-Value']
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
    churn_rate = churned / total

    return {
        'total_customers': total,
        'churned_customers': int(churned),
        'retained_customers': int(total - churned),
        'churn_rate': churn_rate
    }


def print_data_summary(df):
    """Print dataset summary."""
    print(f"Dataset shape: {df.shape}")
    print(f"\nChurn distribution:")
    print(df['Churn'].value_counts())
    print(f"\nChurn rate: {df['Churn'].mean():.2%}")
    print(f"\nMissing values:")
    print(df.isnull().sum().sum())
