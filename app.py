import streamlit as st
import joblib
import numpy as np
import pandas as pd
from utils.preprocessing import clean_data

#  Load model and scaler
model = joblib.load("model/loan_model.pkl")
scaler = joblib.load("model/scaler.pkl")

st.title("Loan Default Prediction App")

# Main numeric inputs
income = st.number_input("Applicant Income")
loan_amount = st.number_input("Loan Amount")
rate_of_interest = st.number_input("Rate of Interest")
credit_score = st.number_input("Credit Score")
interest_rate_spread = st.number_input("Interest Rate Spread")

# Categorical inputs
credit_worthiness = st.selectbox("Credit Worthiness", ["Good", "Bad"])
gender = st.selectbox("Gender", ["Male", "Female"])

# Encode categorical values to match training
credit_worthiness_map = {"Good": 1, "Bad": 0}
gender_map = {"Male": 0, "Female": 1}

credit_worthiness_encoded = credit_worthiness_map[credit_worthiness]
gender_encoded = gender_map[gender]

# Build features DataFrame with encoded values
features = pd.DataFrame([{
    "income": income,
    "loan_amount": loan_amount,
    "rate_of_interest": rate_of_interest,
    "Credit_Score": credit_score,
    "Credit_Worthiness": credit_worthiness_encoded,
    "Gender": gender_encoded,
    "Interest_rate_spread": interest_rate_spread
}])


features_clean = clean_data(features)
features_scaled = scaler.transform(features_clean)


#prediction
prob = model.predict_proba(features_scaled)[0][1]
risk = "high" if prob >0.7 else "medium" if prob >0.4 else "low"
decision = "Reject" if prob > 0.5 else "Approved"

st.write(f"default probability: {prob*100:.2f}%")
st.write(f"risk: {risk}")
st.write(f"decision: {decision}")

# Load sample file
if st.button("Test with sample.csv"):
    sample = pd.read_csv("data/sample.csv")
    sample_clean = clean_data(sample)
    sample_scaled = scaler.transform(sample)
    preds = model.predict_proba(sample_scaled)[:,1]
    st.write("Predictions for sample.csv:", preds)