import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="SmartMeal AI",
    page_icon="🍽️",
    layout="centered"
)

st.title("🍽️ SmartMeal AI")
st.subheader("Restaurant Food Waste Prediction")

st.write(
    "Predict leftover food quantities to help restaurants "
    "reduce food waste."
)

model_path = "model/food_waste_model.pkl"

if not os.path.exists(model_path):
    st.error("Model file not found. Please upload the trained model.")
    st.stop()

model = joblib.load(model_path)

with st.form("prediction_form"):

    restaurant = st.selectbox(
        "Restaurant",
        ["Green Leaf", "Spice Hub", "Urban Bites",
         "Food Plaza", "Tasty Treat"]
    )

    dish = st.selectbox(
        "Dish",
        ["Pizza", "Burger"]
    )

    cooked = st.number_input(
        "Quantity of Food Cooked",
        min_value=0.0,
        value=50.0
    )

    sold = st.number_input(
        "Quantity of Food Sold",
        min_value=0.0,
        value=35.0
    )

    weather = st.selectbox(
        "Weather",
        ["Sunny", "Rainy", "Cloudy"]
    )

    submit = st.form_submit_button("Predict Food Leftover")

if submit:

    if sold > cooked:
        st.error("Quantity sold cannot exceed quantity cooked.")

    else:
        data = pd.DataFrame([{
            "Restaurant": restaurant,
            "Dish": dish,
            "Quantity_Cooked": cooked,
            "Quantity_Sold": sold,
            "Weather": weather
        }])

        prediction = model.predict(data)[0]
        prediction = max(0, prediction)

        st.success(
            f"Predicted Food Leftover: {prediction:.2f}"
        )

        st.info(
            "Use this prediction to plan food preparation "
            "and help reduce restaurant food waste."
        )

st.divider()
st.caption("SmartMeal AI | Machine Learning for Social Good")