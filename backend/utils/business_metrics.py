"""Business metrics and ROI calculations."""

import numpy as np
import pandas as pd


def calculate_business_impact(y_test, y_pred, customer_ltv_avg=18000, retention_cost=500, success_rate=0.40):
    """
    Calculate business impact of churn prediction model.

    Args:
        y_test: True labels
        y_pred: Predicted labels
        customer_ltv_avg: Average customer lifetime value
        retention_cost: Cost of retention offer per customer
        success_rate: % of customers who accept retention offer
    """
    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    total_customers = len(y_test)
    actual_churners = y_test.sum()

    # Scenario A: Without model (do nothing)
    revenue_loss_without_model = actual_churners * customer_ltv_avg

    # Scenario B: With model (send retention offers to predicted churners)
    predicted_churners = y_pred.sum()

    # Cost of sending offers
    offer_costs = predicted_churners * retention_cost

    # Customers actually retained (only true positives can be saved)
    customers_retained = int(tp * success_rate)
    revenue_saved = customers_retained * customer_ltv_avg

    # Customers still lost (false negatives + true positives who didn't accept)
    customers_still_lost = fn + (tp - customers_retained)
    revenue_loss_with_model = customers_still_lost * customer_ltv_avg

    # Total cost with model
    total_cost_with_model = offer_costs + revenue_loss_with_model

    # Savings
    net_savings = revenue_loss_without_model - total_cost_with_model

    # ROI
    roi = net_savings / (offer_costs if offer_costs > 0 else 1)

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
        'revenue_loss_without_model': revenue_loss_without_model,
        'revenue_loss_with_model': revenue_loss_with_model,
        'offer_costs': offer_costs,
        'total_cost_with_model': total_cost_with_model,
        'net_savings': net_savings,
        'roi': roi
    }


def calculate_customer_roi(monthly_charges, tenure, retention_cost, success_rate=0.40):
    """
    Calculate ROI for retaining a specific customer.

    Args:
        monthly_charges: Customer's monthly payment
        tenure: Months with company
        retention_cost: Cost of retention offer
        success_rate: Probability customer accepts offer
    """
    # Customer lifetime value (annual)
    ltv = monthly_charges * 12

    # Expected value of retention
    expected_value = ltv * success_rate

    # ROI
    roi = expected_value / retention_cost if retention_cost > 0 else 0

    # Is it worth retaining?
    worth_retaining = expected_value > retention_cost

    return {
        'ltv': ltv,
        'retention_cost': retention_cost,
        'expected_value': expected_value,
        'roi': roi,
        'worth_retaining': worth_retaining
    }


def get_retention_strategy(monthly_charges, churn_prob, tenure):
    """
    Recommend retention strategy based on customer value and churn risk.

    Args:
        monthly_charges: Customer's monthly payment
        churn_prob: Predicted churn probability
        tenure: Months with company
    """
    # Determine customer segment
    if monthly_charges > 80:
        segment = 'High-Value'
        retention_cost = 1500
        strategy = [
            'Offer 20% discount on annual contract',
            'Assign dedicated account manager',
            'Waive premium feature fees for 3 months'
        ]
    elif monthly_charges > 50:
        segment = 'Medium-Value'
        retention_cost = 500
        strategy = [
            'Offer 15% discount on annual contract',
            'Free device upgrade',
            'Priority customer support'
        ]
    else:
        segment = 'Low-Value'
        retention_cost = 300
        strategy = [
            'Offer 10% discount',
            'Free tech support session',
            'Loyalty points bonus'
        ]

    # Risk level
    if churn_prob > 0.7:
        risk_level = 'HIGH'
        urgency = 'Immediate action required (48 hours)'
    elif churn_prob > 0.4:
        risk_level = 'MEDIUM'
        urgency = 'Contact within 1 week'
    else:
        risk_level = 'LOW'
        urgency = 'Monitor for changes'

    # Calculate ROI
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


def print_business_impact(impact):
    """Print business impact summary."""
    print(f"\n{'='*70}")
    print("BUSINESS IMPACT ANALYSIS")
    print(f"{'='*70}")

    print(f"\nCustomer Base: {impact['total_customers']:,}")
    print(f"Actual Churners: {impact['actual_churners']:,}")
    print(f"Predicted Churners: {impact['predicted_churners']:,}")

    print(f"\n{'─'*70}")
    print("SCENARIO A: Without Model (Do Nothing)")
    print(f"{'─'*70}")
    print(f"Lost customers: {impact['actual_churners']:,}")
    print(f"Revenue loss: ₹{impact['revenue_loss_without_model']:,.0f}")

    print(f"\n{'─'*70}")
    print("SCENARIO B: With Model (Send Retention Offers)")
    print(f"{'─'*70}")
    print(f"Offers sent: {impact['predicted_churners']:,}")
    print(f"Offer cost: ₹{impact['offer_costs']:,.0f}")
    print(f"Customers retained: {impact['customers_retained']:,}")
    print(f"Customers still lost: {impact['customers_still_lost']:,}")
    print(f"Revenue loss: ₹{impact['revenue_loss_with_model']:,.0f}")
    print(f"Total cost: ₹{impact['total_cost_with_model']:,.0f}")

    print(f"\n{'─'*70}")
    print("NET SAVINGS")
    print(f"{'─'*70}")
    print(f"Without model: ₹{impact['revenue_loss_without_model']:,.0f} loss")
    print(f"With model:    ₹{impact['total_cost_with_model']:,.0f} loss")
    print(f"\n💰 NET SAVINGS: ₹{impact['net_savings']:,.0f}/year")
    print(f"📈 ROI: {impact['roi']:.1f}x")
    print(f"{'='*70}\n")
