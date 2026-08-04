# Business metrics and ROI calculations
# This is the "why should we even bother" part of the project

from typing import Any, Dict, Union
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from config import (
    CUSTOMER_LTV_MONTHS,
    USD_TO_INR,
    OFFER_SUCCESS_RATE,
    SEGMENT_BINS,
    SEGMENT_LABELS
)


def calculate_business_impact(
    y_test: pd.Series, 
    y_pred: np.ndarray, 
    customer_ltv_avg: float = 18000.0, 
    retention_cost: float = 500.0, 
    success_rate: float = OFFER_SUCCESS_RATE
) -> Dict[str, Union[int, float]]:
    """
    Compares the business impact of a baseline (do nothing) vs deploying the churn prediction model.
    
    Args:
        y_test: Actual labels.
        y_pred: Predicted labels.
        customer_ltv_avg: Average customer lifetime value.
        retention_cost: Average retention cost.
        success_rate: Acceptance probability of retention offers.
        
    Returns:
        Dictionary of financial and customer retention metrics.
    """
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    total_customers = len(y_test)
    actual_churners = y_test.sum()

    # baseline (do nothing): lost LTV for all churners
    revenue_loss_without_model = actual_churners * customer_ltv_avg

    # model-driven strategy: send offers to predicted churners
    predicted_churners = y_pred.sum()
    offer_costs = predicted_churners * retention_cost

    # only true positives accept offers at the assumed success_rate
    customers_retained = int(tp * success_rate)
    revenue_saved = customers_retained * customer_ltv_avg

    # remaining losses: false negatives + failed conversion true positives
    customers_still_lost = fn + (tp - customers_retained)
    revenue_loss_with_model = customers_still_lost * customer_ltv_avg

    total_cost_with_model = offer_costs + revenue_loss_with_model
    net_savings = revenue_loss_without_model - total_cost_with_model
    roi = net_savings / (offer_costs if offer_costs > 0 else 1.0)

    return {
        'total_customers': total_customers,
        'actual_churners': int(actual_churners),
        'predicted_churners': int(predicted_churners),
        'true_positives': int(tp),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_negatives': int(tn),
        'customers_retained': customers_retained,
        'customers_still_lost': customers_still_lost,
        'revenue_loss_without_model': float(revenue_loss_without_model),
        'revenue_loss_with_model': float(revenue_loss_with_model),
        'offer_costs': float(offer_costs),
        'total_cost_with_model': float(total_cost_with_model),
        'net_savings': float(net_savings),
        'roi': float(roi)
    }


def calculate_customer_roi(
    monthly_charges: float, 
    tenure: int, 
    retention_cost: float, 
    success_rate: float = OFFER_SUCCESS_RATE
) -> Dict[str, Any]:
    """Calculates single-customer ROI to justify retention intervention."""
    ltv = monthly_charges * USD_TO_INR * CUSTOMER_LTV_MONTHS
    expected_value = ltv * success_rate
    roi = expected_value / retention_cost if retention_cost > 0 else 0.0
    worth_retaining = expected_value > retention_cost

    return {
        'ltv': ltv,
        'retention_cost': retention_cost,
        'expected_value': expected_value,
        'roi': roi,
        'worth_retaining': worth_retaining
    }


def get_retention_strategy(
    monthly_charges: float, 
    churn_prob: float, 
    tenure: int,
    retention_offers: Dict[str, float] = None
) -> Dict[str, Any]:
    """Selects the segment-specific retention strategy based on monthly charges and risk."""
    if retention_offers is None:
        retention_offers = {'Low-Value': 300.0, 'Medium-Value': 500.0, 'High-Value': 1500.0}

    if monthly_charges > SEGMENT_BINS[2]:
        segment = SEGMENT_LABELS[2]
        retention_cost = retention_offers[segment]
        strategy = [
            'Offer 20% discount on annual contract',
            'Assign dedicated account manager',
            'Waive premium feature fees for 3 months'
        ]
    elif monthly_charges > SEGMENT_BINS[1]:
        segment = SEGMENT_LABELS[1]
        retention_cost = retention_offers[segment]
        strategy = [
            'Offer 15% discount on annual contract',
            'Free device upgrade',
            'Priority customer support'
        ]
    else:
        segment = SEGMENT_LABELS[0]
        retention_cost = retention_offers[segment]
        strategy = [
            'Offer 10% discount',
            'Free tech support session',
            'Loyalty points bonus'
        ]

    if churn_prob > 0.7:
        risk_level = 'HIGH'
        urgency = 'Immediate action required (48 hours)'
    elif churn_prob > 0.4:
        risk_level = 'MEDIUM'
        urgency = 'Contact within 1 week'
    else:
        risk_level = 'LOW'
        urgency = 'Monitor for changes'

    roi_calc = calculate_customer_roi(monthly_charges, tenure, retention_cost)

    return {
        'segment': segment,
        'risk_level': risk_level,
        'churn_probability': churn_prob,
        'urgency': urgency,
        'retention_cost': retention_cost,
        'recommended_actions': strategy,
        'ltv': roi_calc['ltv'],
        'expected_roi': roi_calc['roi'],
        'worth_retaining': roi_calc['worth_retaining']
    }


def print_business_impact(impact: Dict[str, Any], retention_offers: Dict[str, float] = None) -> None:
    """Print business impact summary details to the console."""
    if retention_offers is None:
        retention_offers = {'Low-Value': 300.0, 'Medium-Value': 500.0, 'High-Value': 1500.0}

    print(f"\n{'='*70}")
    print("BUSINESS IMPACT ANALYSIS")
    print(f"{'='*70}")

    print(f"\nCustomer Base: {impact['total_customers']:,}")
    print(f"Actual Churners: {impact['actual_churners']:,}")
    print("Predicted Churners: {:,}".format(impact['predicted_churners']))

    print(f"\n{'-'*70}")
    print("SCENARIO A: Without Model (Do Nothing)")
    print(f"{'-'*70}")
    print(f"Lost customers: {impact['actual_churners']:,}")
    print(f"Revenue loss: Rs {impact['revenue_loss_without_model']:,.0f}")

    print(f"\n{'-'*70}")
    print("SCENARIO B: With Model (Send Retention Offers)")
    print(f"{'-'*70}")
    print(f"Offers sent: {impact['predicted_churners']:,}")
    print(f"\nRetention Strategy by Segment:")
    print(f"  Low-Value (Rs {retention_offers['Low-Value']:.0f} offer):    ~{impact['predicted_churners'] * 0.33:.0f} customers")
    print(f"  Medium-Value (Rs {retention_offers['Medium-Value']:.0f} offer): ~{impact['predicted_churners'] * 0.30:.0f} customers")
    print(f"  High-Value (Rs {retention_offers['High-Value']:.0f} offer): ~{impact['predicted_churners'] * 0.37:.0f} customers")
    print(f"Offer cost: Rs {impact['offer_costs']:,.0f}")
    print(f"Customers retained: {impact['customers_retained']:,}")
    print(f"Customers still lost: {impact['customers_still_lost']:,}")
    print(f"Revenue loss: Rs {impact['revenue_loss_with_model']:,.0f}")
    print(f"Total cost: Rs {impact['total_cost_with_model']:,.0f}")

    print(f"\n{'-'*70}")
    print("NET SAVINGS")
    print(f"{'-'*70}")
    print(f"Without model: Rs {impact['revenue_loss_without_model']:,.0f} loss")
    print(f"With model:    Rs {impact['total_cost_with_model']:,.0f} loss")
    print(f"\nNET SAVINGS: Rs {impact['net_savings']:,.0f}/year")
    print(f"ROI: {impact['roi']:.1f}x")
    print(f"{'='*70}\n")
