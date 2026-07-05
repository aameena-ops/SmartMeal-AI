import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model/food_waste_model.pkl")
columns = joblib.load("model/model_columns.pkl")

st.set_page_config(page_title="SmartMeal AI", page_icon="🍽️")

st.title("🍽️ SmartMeal AI")
st.subheader("Food Waste Prediction System")

st.write("Enter the event details below.")

# User Inputs
guests = st.number_input("Number of Guests", min_value=1, value=100)

prepared = st.number_input("Food Prepared (kg)", min_value=0.0, value=50.0)

consumed = st.number_input("Food Consumed (kg)", min_value=0.0, value=45.0)

staff = st.number_input("Number of Staff", min_value=1, value=10)

event = st.selectbox(
    "Event Type",
    ["Birthday", "Corporate", "Wedding"]
)

weather = st.selectbox(
    "Weather",
    ["Sunny", "Rainy", "Cloudy"]
)

if st.button("Predict Food Waste"):

    data = {
        "Guests": guests,
        "Food_Prepared_kg": prepared,
        "Food_Consumed_kg": consumed,
        "Staff": staff
    }

    input_df = pd.DataFrame([data])

    input_df["Event_Type_Birthday"] = 1 if event == "Birthday" else 0
    input_df["Event_Type_Corporate"] = 1 if event == "Corporate" else 0
    input_df["Event_Type_Wedding"] = 1 if event == "Wedding" else 0

    input_df["Weather_Cloudy"] = 1 if weather == "Cloudy" else 0
    input_df["Weather_Rainy"] = 1 if weather == "Rainy" else 0
    input_df["Weather_Sunny"] = 1 if weather == "Sunny" else 0

    input_df = input_df.reindex(columns=columns, fill_value=0)

    prediction = model.predict(input_df)[0]

    st.success(f"Predicted Food Waste: {prediction:.2f} kg")

    if prediction < 5:
        st.info("✅ Low Food Waste")
    elif prediction < 15:
        st.warning("⚠ Moderate Food Waste")
    else:
        st.error("❌ High Food Waste")