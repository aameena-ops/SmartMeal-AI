import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("dataset/cleaned_food_waste_1000_named.csv")

# Features and Target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
# Convert target to numeric
y = pd.to_numeric(y, errors="coerce")

# Remove rows with missing target values
mask = y.notna()
X = X[mask]
y = y[mask]

# Convert categorical columns into numbers
X = pd.get_dummies(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
print(X.dtypes)
print(y.dtype)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
score = r2_score(y_test, y_pred)
print(f"r2 score: {score:.2f}%")

# Create model folder if it doesn't exist
os.makedirs("model", exist_ok=True)

# Save model
joblib.dump(model, "model/food_waste_model.pkl")
joblib.dump(X.columns.tolist(), "model/model_columns.pkl")

print("Model trained successfully!")
print("Model saved in model/food_waste_model.pkl")