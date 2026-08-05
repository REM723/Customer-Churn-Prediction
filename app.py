"""Minimal Streamlit front-end for the churn model.

Form -> src.inference.predict -> probability, decision, SHAP drivers, recommendation.
Run: streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from src.explain import tree_explanation, top_drivers
from src.feature_engineering import add_engineered_features
from src.inference import _load, predict
import pandas as pd

st.set_page_config(page_title="Churn Decision", page_icon="📉")
st.title("Customer Churn — Retention Decision")
st.caption("Predicts churn probability and whether to send the $40 retention offer, "
           "using the profit-optimized threshold.")

YESNO = ["Yes", "No"]
INET = ["DSL", "Fiber optic", "No"]
ADDON = ["Yes", "No", "No internet service"]

with st.form("customer"):
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("gender", ["Female", "Male"])
        SeniorCitizen = st.selectbox("SeniorCitizen", [0, 1])
        Partner = st.selectbox("Partner", YESNO)
        Dependents = st.selectbox("Dependents", YESNO)
        tenure = st.number_input("tenure (months)", 0, 100, 5)
        PhoneService = st.selectbox("PhoneService", YESNO)
        MultipleLines = st.selectbox("MultipleLines", ["Yes", "No", "No phone service"])
        InternetService = st.selectbox("InternetService", INET)
        OnlineSecurity = st.selectbox("OnlineSecurity", ADDON)
        OnlineBackup = st.selectbox("OnlineBackup", ADDON)
    with c2:
        DeviceProtection = st.selectbox("DeviceProtection", ADDON)
        TechSupport = st.selectbox("TechSupport", ADDON)
        StreamingTV = st.selectbox("StreamingTV", ADDON)
        StreamingMovies = st.selectbox("StreamingMovies", ADDON)
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("PaperlessBilling", YESNO)
        PaymentMethod = st.selectbox("PaymentMethod", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        MonthlyCharges = st.number_input("MonthlyCharges", 0.0, 200.0, 70.0)
        TotalCharges = st.number_input("TotalCharges", 0.0, 10000.0, 350.0)
    submitted = st.form_submit_button("Score customer")

if submitted:
    customer = {k: v for k, v in locals().items() if k in {
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"}}
    out = predict(customer)
    st.metric("Churn probability", f"{out['probability']*100:.1f}%")
    if out["decision"] == "offer_retention":
        st.error(f"DECISION: send retention offer (threshold {out['threshold_used']:.2f})")
        st.write("**Recommendation:** high churn risk — extend the $40 retention offer; "
                 "expected value favors acting given the $600 CLV at stake.")
    else:
        st.success(f"DECISION: no action (threshold {out['threshold_used']:.2f})")
        st.write("**Recommendation:** low churn risk — no offer needed; spend retention budget elsewhere.")

    # Per-customer SHAP drivers
    pipe, _ = _load()
    df = add_engineered_features(pd.DataFrame([customer]))
    expl, _ = tree_explanation(pipe, df)
    st.subheader("Top churn drivers for this customer")
    for name, val in top_drivers(expl, 0, k=5):
        st.write(f"- `{name}` → SHAP {val:+.3f}")
