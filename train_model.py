# train_models.py

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("C:\\Users\\manya\\OneDrive\\Desktop\\gitlabws\\pythonws\\rentpredictor\\lucknow_housing_5000.csv")
print("✅ Dataset loaded. Total rows:", len(df))

# -----------------------------
# 2. Features and Targets
# -----------------------------
X = df[['area', 'rooms', 'location', 'furnishing', 'age', 'year']]
y_rent = df['rent']
y_price = df['price']

# -----------------------------
# 3. Train/Test Split
# -----------------------------
X_train_rent, X_test_rent, y_train_rent, y_test_rent = train_test_split(
    X, y_rent, test_size=0.2, random_state=42
)

X_train_price, X_test_price, y_train_price, y_test_price = train_test_split(
    X, y_price, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Train Models
# -----------------------------
# Rent model
rent_model = RandomForestRegressor(n_estimators=200, random_state=42)
rent_model.fit(X_train_rent, y_train_rent)

# Price model
price_model = RandomForestRegressor(n_estimators=200, random_state=42)
price_model.fit(X_train_price, y_train_price)

print("✅ Models trained successfully.")

# -----------------------------
# 5. Evaluate Models
# -----------------------------
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n{name} Model Performance:")
    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"R² Score: {r2:.4f}")

evaluate_model(rent_model, X_test_rent, y_test_rent, "Rent")
evaluate_model(price_model, X_test_price, y_test_price, "Buy Price")

# -----------------------------
# 6. Save Models
# -----------------------------
pickle.dump(rent_model, open("rent_model.pkl", "wb"))
pickle.dump(price_model, open("buy_model.pkl", "wb"))
print("\n✅ Models saved as 'rent_model.pkl' and 'buy_model.pkl'")

# -----------------------------
# 7. Predict Example (Optional)
# -----------------------------
example_input = [[1200, 3, 3, 1, 5, 2025]]  # area, rooms, location, furnishing, age, year
predicted_rent = rent_model.predict(example_input)[0]
predicted_price = price_model.predict(example_input)[0]
print(f"\nExample Prediction for 2025:")
print(f"Predicted Rent: ₹{predicted_rent:,.0f}")
print(f"Predicted Price: ₹{predicted_price:,.0f}")
