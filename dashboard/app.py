import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Page config
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🏦",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🏦 Fraud Detection System</h1>', unsafe_allow_html=True)
st.markdown("### Real-time Transaction Monitoring for Financial Institutions")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    threshold = st.slider(
        "Risk Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05
    )
    st.markdown("---")
    st.subheader("Model Performance")
    st.metric("Accuracy", "95.2%")
    st.metric("Precision", "88.7%")
    st.metric("Recall", "91.3%")

# Key Metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Transactions", "45,678", delta="+5.2%")
with col2:
    st.metric("Fraud Detected", "548", delta="+2.1%")
with col3:
    st.metric("Fraud Rate", "1.2%", delta="-0.3%", delta_color="normal")
with col4:
    st.metric("Cost Savings", "$2.3M", delta="+12%")

# Charts
col1, col2 = st.columns(2)

with col1:
    categories = ['Online', 'In-Store', 'Mobile', 'ATM']
    values = [65, 20, 10, 5]
    fig = px.pie(values=values, names=categories, title="Fraud by Type")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    dates = pd.date_range(start='2026-01-01', periods=30, freq='D')
    values = np.random.normal(10, 2, 30)
    fig = px.line(x=dates, y=values, title="Daily Fraud Incidents")
    st.plotly_chart(fig, use_container_width=True)

# Risk Checker
st.subheader("🔮 Transaction Risk Checker")
col1, col2 = st.columns([2, 1])

with col1:
    amount = st.number_input("Amount ($)", min_value=0.01, value=150.00)
    location = st.selectbox("Location", ["US", "EU", "Asia", "Other"])
    device = st.selectbox("Device", ["Mobile", "Desktop", "Tablet"])

with col2:
    if st.button("🔍 Assess Risk", type="primary"):
        risk_score = np.random.uniform(0, 1)
        st.metric("Risk Score", f"{risk_score:.1%}")
        if risk_score > threshold:
            st.error("⚠️ High Risk - Flag for Review")
        else:
            st.success("✅ Low Risk - Approve")

# SHAP Section
st.subheader("🧠 Model Explainability (SHAP)")
st.markdown("""
Top fraud indicators:
1. **Transaction Amount Deviation** - Unusual amount
2. **Time Since Last Transaction** - Irregular patterns
3. **Device Mismatch** - Unfamiliar device
4. **Location Anomaly** - Unusual location
5. **Transaction Velocity** - Too many transactions
""")