import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="University Clustering", layout="centered")

st.title("🎓 University Clustering using K-Means")
st.write("Predict cluster for a university based on features")

# Load model & scaler
with open("kmeans_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# User input
st.subheader("Enter University Details")

input_data = []
feature_names = ["SAT", "Top10", "Accept", "SFRatio", "Expenses", "GradRate"]

for feature in feature_names:
    value = st.number_input(f"{feature}", value=50.0)
    input_data.append(value)

if st.button("Predict Cluster"):
    scaled_input = scaler.transform([input_data])
    cluster = model.predict(scaled_input)[0]
    st.success(f"📌 This university belongs to **Cluster {cluster}**")
