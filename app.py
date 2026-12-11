
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# -------------------------------------------------
# 1. Load the trained model and preprocessing data
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "models/trained_model.pkl")

preprocessing = joblib.load(
    BASE_DIR / "models/preprocessing.pkl"
)

# -------------------------------------------------
# 2. Page configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Bike Rental Demand Predictor",
    page_icon="🚲",
    layout="wide"
)

st.title("🚲 Bike Rental Demand Predictor")

st.markdown(
    "Predict hourly bike rental demand using "
    "weather, seasonal and temporal information."
)

st.divider()

# -------------------------------------------------
# 3. User inputs
# -------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("📅 Date and Time")

    year = st.selectbox(
        "Year",
        [2011, 2012]
    )

    month = st.selectbox(
        "Month",
        list(range(1, 13))
    )

    season = st.selectbox(
        "Season",
        ["Spring", "Summer", "Fall", "Winter"]
    )

    hour = st.slider(
        "Hour of the day",
        0, 23, 8
    )

    weekday = st.selectbox(
        "Day of the week",
        [
            "Sunday", "Monday", "Tuesday",
            "Wednesday", "Thursday",
            "Friday", "Saturday"
        ]
    )

    holiday = st.checkbox("Public holiday")

with col2:

    st.subheader("🌤️ Weather Conditions")

    weather = st.selectbox(
        "Weather situation",
        [
            "Clear",
            "Mist or Cloudy",
            "Light Rain or Snow",
            "Heavy Rain or Snow"
        ]
    )

    temperature = st.slider(
        "Normalized temperature",
        0.0, 1.0, 0.5, 0.01
    )

    feels_like = st.slider(
        "Normalized perceived temperature",
        0.0, 1.0, 0.5, 0.01
    )

    humidity = st.slider(
        "Humidity (%)",
        0, 100, 50
    )

    windspeed = st.slider(
        "Normalized wind speed",
        0.0, 1.0, 0.2, 0.01
    )

# -------------------------------------------------
# 4. Convert user inputs into model features
# -------------------------------------------------

season_mapping = {
    "Spring": 1,
    "Summer": 2,
    "Fall": 3,
    "Winter": 4
}

weekday_mapping = {
    "Sunday": 0,
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6
}

weather_mapping = {
    "Clear": 1,
    "Mist or Cloudy": 2,
    "Light Rain or Snow": 3,
    "Heavy Rain or Snow": 4
}

workingday = int(
    weekday not in ["Saturday", "Sunday"]
    and not holiday
)

# -------------------------------------------------
# 5. Prediction
# -------------------------------------------------

st.divider()

if st.button(
    "Predict Bike Rental Demand",
    type="primary",
    use_container_width=True
):

    input_data = pd.DataFrame([{
        "season": season_mapping[season],
        "yr": year - 2011,
        "mnth": month,
        "hr": hour,
        "holiday": int(holiday),
        "weekday": weekday_mapping[weekday],
        "workingday": workingday,
        "weathersit": weather_mapping[weather],
        "temp": temperature,
        "atemp": feels_like,
        "hum": humidity / 100,
        "windspeed": windspeed
    }])

    # One-hot encode the input
    input_data = pd.get_dummies(
        input_data,
        columns=preprocessing["categorical_columns"],
        dtype=int
    )

    # Match original model features
    input_data = input_data.reindex(
        columns=preprocessing["original_features"],
        fill_value=0
    )

    # Apply the same feature engineering
    for column in preprocessing["original_features"]:
        if column.startswith("hr_"):
            input_data[column + "_workingday"] = (
                input_data[column] *
                input_data["workingday"]
            )

    input_data["temp_humidity"] = (
        input_data["temp"] * input_data["hum"]
    )

    # Match final model features
    input_data = input_data.reindex(
        columns=preprocessing["feature_columns"],
        fill_value=0
    )

    # Make prediction
    prediction = model.predict(input_data)[0]

    prediction = max(0, prediction)

    st.success("Prediction generated successfully!")

    st.metric(
        "Predicted Hourly Bike Rentals",
        f"{round(prediction)} bikes"
    )

# -------------------------------------------------
# 6. Model performance information
# -------------------------------------------------

st.divider()

st.subheader("📊 Model Performance")

m1, m2, m3 = st.columns(3)

m1.metric("R² Score", "83.23%")
m2.metric("MAE", "49.98 bikes")
m3.metric("RMSE", "72.87 bikes")

st.caption(
    "Algorithm: Linear Regression with Feature Engineering"
)
