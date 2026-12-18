
import streamlit as st
import requests
import pandas as pd

st.set_page_config(
    page_title="Intelligent Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

if "history" not in st.session_state:
    st.session_state.history = []

st.title("Intelligent Fraud Detection System")
st.caption("Machine Learning Based Credit Card Transaction Analysis")

st.subheader("Enter Transaction Details")

with st.form("fraud_form"):
    time = st.number_input("Transaction Time", min_value=0.0, value=0.0)
    amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0)

    st.write("Transaction Features (V1–V28)")

    features = {}
    columns = st.columns(4)

    for i in range(1, 29):
        with columns[(i - 1) % 4]:
            features[f"V{i}"] = st.number_input(
                f"V{i}", value=0.0, format="%.6f"
            )

    submitted = st.form_submit_button("Check Transaction")

if submitted:
    transaction = {
        "features": {
            "Time": time,
            **features,
            "Amount": amount
        }
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=transaction,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            probability = result["fraud_probability"]
            prediction = result["prediction"]

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric("Prediction", prediction)
            col2.metric("Fraud Probability", f"{probability * 100:.2f}%")

            st.write("Fraud Risk Score")
            st.progress(probability)

            if prediction == "Fraudulent":
                st.error("Potential fraudulent transaction detected!")
            else:
                st.success("Transaction classified as legitimate.")

            st.session_state.history.append({
                "Amount": amount,
                "Prediction": prediction,
                "Fraud Probability": f"{probability * 100:.2f}%"
            })

        else:
            st.error(f"API Error: {response.text}")

    except requests.exceptions.RequestException:
        st.error("Cannot connect to FastAPI. Please check that the API is running.")

st.divider()
st.subheader("Transaction History")

if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, use_container_width=True)
    st.metric("Transactions Analyzed", len(history_df))
else:
    st.info("No transactions analyzed yet.")
