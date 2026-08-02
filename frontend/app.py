"""Streamlit UI for churn prediction with ROI calculator."""

import sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from utils.business_metrics import get_retention_strategy

ARTIFACT = Path(__file__).parent.parent / "artifacts" / "churn_model.joblib"


@st.cache_resource
def load_model():
    """Load trained model bundle."""
    if ARTIFACT.exists():
        return joblib.load(ARTIFACT)
    return None


st.set_page_config(page_title="Churn Prediction", layout="wide")
st.title("💼 Customer Churn Prediction & ROI Calculator")
st.caption("Business-optimized ML system for customer retention")

# Load model
bundle = load_model()

if not bundle:
    st.error("⚠ No trained model found. Run `python scripts/train.py` first.")
    st.stop()

model = bundle['model']
scaler = bundle['scaler']
feature_names = bundle['feature_names']
optimal_threshold = bundle['threshold']

# Show model info
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Model", bundle['model_name'])
with col2:
    st.metric("Accuracy", f"{bundle['metrics']['accuracy']:.1%}")
with col3:
    st.metric("AUC-ROC", f"{bundle['metrics']['auc_roc']:.3f}")
with col4:
    st.metric("Annual Savings", f"₹{bundle['business_impact']['net_savings']/10000000:.2f}Cr")

st.markdown("---")

# Customer Input Form
st.subheader("📋 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["No", "Yes"])
    dependents = st.selectbox("Has Dependents", ["No", "Yes"])

with col2:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

with col3:
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])

col1, col2, col3 = st.columns(3)

with col1:
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])

with col3:
    payment_method = st.selectbox("Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly_charges = st.number_input("Monthly Charges (₹)", 500, 10000, 1500, step=100)

total_charges = tenure * monthly_charges

# Predict button
if st.button("🔍 Predict Churn Risk & Calculate ROI", type="primary"):

    # Prepare input
    input_data = {
        'customerID': 'TEST001',
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'Churn': 0  # Placeholder
    }

    # Engineer features (same as training)
    df_input = pd.DataFrame([input_data])
    df_input['LTV'] = df_input['MonthlyCharges'] * 12
    df_input['revenue_per_month'] = df_input['TotalCharges'] / (df_input['tenure'] + 1)
    df_input['is_new_customer'] = (df_input['tenure'] < 6).astype(int)
    df_input['is_monthly_contract'] = (df_input['Contract'] == 'Month-to-month').astype(int)
    df_input['customer_segment'] = pd.cut(
        df_input['MonthlyCharges'],
        bins=[0, 50, 80, 200],
        labels=['Low-Value', 'Medium-Value', 'High-Value']
    )

    # Preprocess
    from models.classifier import preprocess_features
    X_input, _ = preprocess_features(df_input, fit_scaler=False, scaler=scaler)

    # Align features
    for col in feature_names:
        if col not in X_input.columns:
            X_input[col] = 0
    X_input = X_input[feature_names]

    # Predict
    churn_prob = model.predict_proba(X_input)[0, 1]
    churn_prediction = int(churn_prob >= optimal_threshold)

    # Get retention strategy
    strategy = get_retention_strategy(monthly_charges, churn_prob, tenure)

    st.markdown("---")
    st.subheader("📊 Prediction Results")

    # Risk display
    col1, col2, col3 = st.columns(3)

    with col1:
        if strategy['risk_level'] == 'HIGH':
            st.error(f"🚨 {strategy['risk_level']} RISK")
        elif strategy['risk_level'] == 'MEDIUM':
            st.warning(f"⚠️ {strategy['risk_level']} RISK")
        else:
            st.success(f"✅ {strategy['risk_level']} RISK")

        st.metric("Churn Probability", f"{churn_prob:.1%}")

    with col2:
        st.info(f"📊 **Segment:** {strategy['segment']}")
        st.metric("Customer LTV (Annual)", f"₹{strategy['ltv']:,.0f}")

    with col3:
        st.metric("Retention Offer Cost", f"₹{strategy['retention_cost']:,}")
        st.metric("Expected ROI", f"{strategy['expected_roi']:.1f}x")

    # Recommended actions
    st.markdown("---")
    st.subheader("💡 Recommended Actions")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.write(f"**Urgency:** {strategy['urgency']}")
        st.write("**Retention Strategy:**")
        for action in strategy['recommended_actions']:
            st.write(f"  • {action}")

    with col2:
        # ROI breakdown
        st.write("**Business Calculation:**")
        st.write(f"LTV: ₹{strategy['ltv']:,}")
        st.write(f"Retention Cost: ₹{strategy['retention_cost']:,}")
        st.write(f"Success Rate: 40%")
        st.write(f"Expected Value: ₹{strategy['ltv'] * 0.4:,.0f}")
        st.write(f"**ROI: {strategy['expected_roi']:.1f}x**")

        if strategy['worth_retaining']:
            st.success("✅ Worth Retaining")
        else:
            st.error("❌ Cost > Value")

    # Risk factors (simplified)
    st.markdown("---")
    st.subheader("🔍 Key Risk Factors")

    risk_factors = []
    if contract == "Month-to-month":
        risk_factors.append(("Month-to-month contract", "HIGH", "+35% risk"))
    if tenure < 6:
        risk_factors.append(("New customer (< 6 months)", "HIGH", "+25% risk"))
    if payment_method == "Electronic check":
        risk_factors.append(("Electronic check payment", "MEDIUM", "+12% risk"))
    if internet_service == "Fiber optic":
        risk_factors.append(("Fiber optic service", "MEDIUM", "+10% risk"))

    if risk_factors:
        for factor, level, impact in risk_factors:
            if level == "HIGH":
                st.error(f"🔴 {factor}: {impact}")
            else:
                st.warning(f"🟡 {factor}: {impact}")
    else:
        st.success("✅ No major risk factors detected")

# Sidebar - Model Info
with st.sidebar:
    st.header("📈 Model Performance")
    st.write(f"**Model:** {bundle['model_name']}")
    st.write(f"**Accuracy:** {bundle['metrics']['accuracy']:.1%}")
    st.write(f"**Precision:** {bundle['metrics']['precision']:.1%}")
    st.write(f"**Recall:** {bundle['metrics']['recall']:.1%}")
    st.write(f"**AUC-ROC:** {bundle['metrics']['auc_roc']:.3f}")

    st.markdown("---")
    st.header("💰 Business Impact")
    impact = bundle['business_impact']
    st.write(f"**Customers Saved:** {impact['customers_retained']:,}")
    st.write(f"**Annual Savings:** ₹{impact['net_savings']/10000000:.2f} Cr")
    st.write(f"**ROI:** {impact['roi']:.1f}x")

    st.markdown("---")
    st.header("ℹ️ About")
    st.caption("Business-optimized churn prediction with cost-sensitive learning and ROI optimization.")
    st.caption("Threshold optimized for business cost (0.35 vs default 0.5)")

st.markdown("---")
st.caption("Built with XGBoost, SMOTE, and business-first ML thinking | TCS Prime AI/ML Project")
