import streamlit as st
import pickle
import pandas as pd

# Model aur Encoder load karein
with open("linear_regression_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    encoders = pickle.load(f)

st.title("House Price Prediction")

# Input Fields
area = st.number_input("Area", min_value=0)
bedrooms = st.number_input("Bedrooms", min_value=1)
bathrooms = st.number_input("Bathrooms", min_value=1)
stories = st.number_input("Stories", min_value=1)
parking = st.number_input("Parking", min_value=0)

mainroad = st.selectbox("Mainroad", ["yes", "no"])
guestroom = st.selectbox("Guestroom", ["yes", "no"])
basement = st.selectbox("Basement", ["yes", "no"])
hotwaterheating = st.selectbox("Hot Water Heating", ["yes", "no"])
airconditioning = st.selectbox("Air Conditioning", ["yes", "no"])
prefarea = st.selectbox("Prefarea", ["yes", "no"])
furnishingstatus = st.selectbox("Furnishing Status", ["furnished", "semi-furnished", "unfurnished"])

if st.button("Predict Price"):
    data = {
        'area': [area], 'bedrooms': [bedrooms], 'bathrooms': [bathrooms], 
        'stories': [stories], 'mainroad': [mainroad], 'guestroom': [guestroom],
        'basement': [basement], 'hotwaterheating': [hotwaterheating],
        'airconditioning': [airconditioning], 'parking': [parking],
        'prefarea': [prefarea], 'furnishingstatus': [furnishingstatus]
    }
    
    input_df = pd.DataFrame(data)
    
    # Transformation (Model ke mutabiq)
    for col in ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']:
        input_df[col] = encoders[col].transform(input_df[col])
    
    prediction = model.predict(input_df)
    st.success(f"Predicted House Price: {prediction[0]:,.2f}")
