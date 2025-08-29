import streamlit as st
import pandas as pd
import joblib

model = joblib.load("housing_price_model.pkl")

st.title("PREDICTING HOUSING PRICES")

size = st.number_input("Enter House Size (in square feet)")
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10)
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=5)
location = st.selectbox("Location", ["Urban", "Rural"])
garage = st.selectbox("Garage", ["Yes", "No"])
garden = st.selectbox("Garden", ["Yes", "No"])

input_data = pd.DataFrame(
    {
        "size": [size],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "location": [1 if location == "Urban" else 0],
        "garage": [1 if garage == "Yes" else 0],
        "garden": [1 if garden == "Yes" else 0],
    }
)

if st.button("Predict"):
    price_prediction = model.predict(input_data)
    st.write(f"Estimated House Price: ${price_prediction[0]:,.2f}")
