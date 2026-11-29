import gradio as gr
import pandas as pd
import joblib
import os

model = joblib.load("model/food_waste_model.pkl")

def predict_food_waste(restaurant, dish, cooked, sold, weather):
    if sold > cooked:
        return "Quantity sold cannot exceed quantity cooked."

    data = pd.DataFrame([{
        "Restaurant": restaurant,
        "Dish": dish,
        "Quantity_Cooked": cooked,
        "Quantity_Sold": sold,
        "Weather": weather
    }])

    prediction = max(0, model.predict(data)[0])
    return f"Predicted Food Leftover: {prediction:.2f}"

with gr.Blocks(title="SmartMeal AI") as app:
    gr.Markdown("# 🍽️ SmartMeal AI")
    gr.Markdown("### Restaurant Food Waste Prediction")
    gr.Markdown("Machine Learning for Social Good")

    restaurant = gr.Dropdown(
        ["Green Leaf", "Spice Hub", "Urban Bites",
         "Food Plaza", "Tasty Treat"],
        label="Restaurant",
        value="Green Leaf"
    )

    dish = gr.Dropdown(
        ["Pizza", "Burger"],
        label="Dish",
        value="Pizza"
    )

    cooked = gr.Number(label="Quantity Cooked", value=50)
    sold = gr.Number(label="Quantity Sold", value=35)

    weather = gr.Dropdown(
        ["Sunny", "Rainy", "Cloudy"],
        label="Weather",
        value="Rainy"
    )

    button = gr.Button("Predict Food Leftover")
    result = gr.Textbox(label="Prediction Result")

    button.click(
        predict_food_waste,
        [restaurant, dish, cooked, sold, weather],
        result
    )

app.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)