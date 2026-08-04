# Streamlit dashboard for churn prediction
# run with: streamlit run frontend/app.py

import sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# need this so we can import from backend/
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from utils.business_metrics import get_retention_strategy
from core.data_loader import engineer_features
from config import OFFER_SUCCESS_RATE, USD_TO_INR

ARTIFACT = Path(__file__).parent.parent / "artifacts" / "churn_model.joblib"


@st.cache_resource
def load_model():
    """Load the trained model bundle from disk."""
    if ARTIFACT.exists():
        return joblib.load(ARTIFACT)
    return None


st.set_page_config(page_title="Churn Prediction & ROI Calculator", layout="wide")

# custom CSS to make the metrics cards look nicer
st.markdown("""
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    h1, h2, h3 { color: #f8fafc; font-weight: 600; }
    .stMetric { background-color: #1e293b; padding: 12px; border-radius: 8px; border: 1px solid #334155; min-height: 120px; display: flex; flex-direction: column; justify-content: space-between; }
    .stMetric label { color: #94a3b8 !important; font-size: 0.85rem !important; }
    .stMetric [data-testid="stMetricValue"] { color: #f8fafc !important; font-size: 1.4rem !important; font-weight: 700; }
    </style>
""", unsafe_allow_html=True)

st.title("💼 Customer Churn Prediction & ROI Calculator")
st.caption("Business-optimized ML system for customer retention")

bundle = load_model()

if not bundle:
    st.error("⚠ No trained model found. Run `python scripts/train.py` first.")
    st.stop()

model = bundle['model']
scaler = bundle['scaler']
feature_names = bundle['feature_names']
optimal_threshold = bundle['threshold']

# show model performance at the top so you can see how good the model is
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Model Architecture", bundle['model_name'])
m2.metric("Test Accuracy", f"{bundle['metrics']['accuracy']:.1%}")
m3.metric("Churn Recall", f"{bundle['metrics']['recall']:.1%}")
m4.metric("AUC-ROC Score", f"{bundle['metrics']['auc_roc']:.3f}")
m5.metric("Net Annual Savings", f"₹{bundle['business_impact']['net_savings']/10000000:.2f} Cr")

st.markdown("<br>", unsafe_allow_html=True)

# input form
with st.container(border=True):
    st.markdown("### 📋 Customer Profile & Subscriptions")

    with st.expander("👤 Personal & Demographic Info", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            partner = st.selectbox("Has Partner", ["No", "Yes"])
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12, step=1)
        with col2:
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            dependents = st.selectbox("Has Dependents", ["No", "Yes"])

    with st.expander("💳 Account & Billing Details", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
        with col2:
            payment_method = st.selectbox("Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly_charges = st.number_input("Monthly Charges (₹)", min_value=500, max_value=10000, value=1500, step=100)

    with st.expander("🛠️ Subscribed Services", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            phone_service = st.selectbox("Phone Service", ["No", "Yes"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

        with col2:
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

        with col3:
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

total_charges = tenure * monthly_charges

if st.button("🚀 Analyze Churn Risk & Calculate ROI", type="primary", use_container_width=True):

    # Convert entered INR charges to USD for the ML model and segment categorization
    monthly_charges_usd = monthly_charges / USD_TO_INR
    total_charges_usd = total_charges / USD_TO_INR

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
        'MonthlyCharges': monthly_charges_usd,
        'TotalCharges': total_charges_usd,
        'Churn': 0
    }

    # same feature engineering as train.py - has to match exactly
    df_input = pd.DataFrame([input_data])
    df_input = engineer_features(df_input)

    from models.classifier import preprocess_features
    X_input, _ = preprocess_features(df_input, fit_scaler=False, scaler=scaler)

    # add missing one-hot columns as 0 (not all categories show up for single customer)
    for col in feature_names:
        if col not in X_input.columns:
            X_input[col] = 0
    X_input = X_input[feature_names]

    retention_offers = bundle.get('retention_offers')
    churn_prob = model.predict_proba(X_input)[0, 1]
    # print(f"DEBUG: churn_prob={churn_prob}, threshold={optimal_threshold}")
    strategy = get_retention_strategy(
        monthly_charges_usd, 
        churn_prob, 
        tenure, 
        retention_offers=retention_offers,
        threshold=optimal_threshold
    )

    st.markdown("<br>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("📄 Prediction & Business ROI Report")
        st.caption("Generated Evaluation & Retention Assessment")

        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.metric("Risk Status", f"{strategy['risk_level']} RISK", delta=f"Segment: {strategy['segment']}", delta_color="normal" if strategy['risk_level'] != "HIGH" else "inverse")

        with m2:
            st.metric("Predicted Churn Risk", f"{churn_prob:.1%}", delta="Threshold: {:.2f}".format(optimal_threshold), delta_color="off")

        with m3:
            st.metric("Annual Customer LTV", f"₹{strategy['ltv']:,.0f}", delta=f"Monthly: ₹{monthly_charges:,}", delta_color="off")

        with m4:
            st.metric("Retention Offer Budget", f"₹{strategy['retention_cost']:,}", delta=f"Expected ROI: {strategy['expected_roi']:.1f}x", delta_color="normal")


        c1, c2 = st.columns(2, border=True)

        with c1:
            st.subheader("💡 Retention Strategy")
            st.markdown(f"**Action Urgency:** `{strategy['urgency']}`")
            st.markdown("**Recommended Actions:**")
            for action in strategy['recommended_actions']:
                st.markdown(f"- {action}")

        with c2:
            st.subheader("📈 Business Economics")
            st.markdown(f"- **LTV (Annual):** ₹{strategy['ltv']:,}")
            st.markdown(f"- **Retention Offer Budget:** ₹{strategy['retention_cost']:,}")
            st.markdown(f"- **Offer Acceptance Rate:** {OFFER_SUCCESS_RATE * 100:.0f}%")
            st.markdown(f"- **Expected Net Value:** ₹{strategy['ltv'] * OFFER_SUCCESS_RATE:,.0f}")
            if strategy['worth_retaining']:
                st.success(f"✅ **Worth Retaining** (Net ROI: {strategy['expected_roi']:.1f}x)")
            else:
                st.error("❌ **Not Worth Retaining** (Cost exceeds expected value)")

        # risk factors - these percentages are from the feature importance analysis
        st.subheader("🔍 Primary Risk Drivers")

        risk_factors = []
        if contract == "Month-to-month":
            risk_factors.append(("Month-to-month contract type", "HIGH", "+35% churn risk impact"))
        if tenure < 6:
            risk_factors.append(("New customer account (< 6 months tenure)", "HIGH", "+25% churn risk impact"))
        if payment_method == "Electronic check":
            risk_factors.append(("Electronic check payment method", "MEDIUM", "+12% churn risk impact"))
        if internet_service == "Fiber optic":
            risk_factors.append(("Fiber optic internet service tier", "MEDIUM", "+10% churn risk impact"))

        if risk_factors:
            for factor, level, impact in risk_factors:
                if level == "HIGH":
                    st.error(f"🔴 **{factor}**: {impact}")
                else:
                    st.warning(f"🟡 **{factor}**: {impact}")
        else:
            st.success("✅ No critical risk drivers detected for this profile.")
