from preprocessing import preprocess
import streamlit as st
import pandas as pd
import pickle

# Title
st.title("Fraud Detection")

# Load model
model = pickle.load(open("model.pkl", "rb"))

# 🔥 Load only 1 row (avoid memory issue)
df = pd.read_csv("train_merged.csv", nrows=100)   # small sample for randomness

# User input
amount = st.number_input("Enter Transaction Amount")

if st.button("Predict"):
    
    # 🔹 Take random sample
    sample = df.sample(1).copy()

    # 🔹 Update amount
    if "TransactionAmt" in sample.columns:
        sample["TransactionAmt"] = amount

    # 🔹 Apply SAME preprocessing as training
    from preprocessing import preprocess
    sample = preprocess(sample)

    # 🔹 Drop unwanted columns
    for col in ["isFraud", "TransactionID"]:
        if col in sample.columns:
            sample = sample.drop(col, axis=1)

    # 🔹 Ensure all columns exist
    for col in model.get_booster().feature_names:
        if col not in sample.columns:
            sample[col] = 0

    # 🔹 Match column order
    sample = sample[model.get_booster().feature_names]

    # 🔹 Prediction
    pred = model.predict_proba(sample)[:, 1][0]

    # 🔹 Output
    st.write("Fraud Probability:", float(pred))

    if pred > 0.5:
        st.error("⚠️ Fraud Transaction")
    else:
        st.success("✅ Normal Transaction")
