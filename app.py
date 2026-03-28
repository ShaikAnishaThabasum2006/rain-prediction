import streamlit as st
import pickle
import pandas as pd

# Load trained model
model = pickle.load(open("rain_model.pkl", "rb"))

# Title
st.title("🌧️ Rain Prediction App")

st.write("Enter weather details to predict rainfall:")

# Input fields
pressure = st.number_input("Pressure")
maxtemp = st.number_input("Max Temperature")
temperature = st.number_input("Temperature")
mintemp = st.number_input("Min Temperature")
dewpoint = st.number_input("Dew Point")
humidity = st.number_input("Humidity")
cloud = st.number_input("Cloud")
sunshine = st.number_input("Sunshine")
winddirection = st.number_input("Wind Direction")
windspeed = st.number_input("Wind Speed")

# Prediction button
if st.button("Predict"):

    # Create DataFrame (IMPORTANT FIX)
    input_data = pd.DataFrame({
        'pressure': [pressure],
        'maxtemp': [maxtemp],
        'temparature': [temperature],  # same spelling as dataset
        'mintemp': [mintemp],
        'dewpoint': [dewpoint],
        'humidity': [humidity],
        'cloud': [cloud],
        'sunshine': [sunshine],
        'winddirection': [winddirection],
        'windspeed': [windspeed]
    })

    # Prediction
    prediction = model.predict(input_data)

    # Output
    if prediction[0] == 1:
        st.success("🌧️ Rain Expected Tomorrow")
    else:
        st.success("☀️ No Rain Tomorrow")