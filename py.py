# ================================================================
# 🧠 Predict dishes, amount, quantity, customers & sales
# Using LightGBM (full deployment ready for Flask)
# ================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier, LGBMRegressor
import joblib

# -----------------------------
# 🔹 Load dataset
# -----------------------------
file_path = "customer_orders_expanded_2024_2025.csv"
df = pd.read_csv(file_path)

# -----------------------------
# 🔹 Date processing
# -----------------------------
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df = df.dropna(subset=['date'])
df = df.sort_values('date')

# Use last 365 days
latest_date = df['date'].max()
train_start = latest_date - pd.Timedelta(days=365)
df = df[df['date'] >= train_start]

# -----------------------------
# 🔹 Date features
# -----------------------------
df['Day'] = df['date'].dt.day
df['Month'] = df['date'].dt.month
df['Year'] = df['date'].dt.year
df['DayOfWeek'] = df['date'].dt.dayofweek

# -----------------------------
# 🔹 Encode dish names
# -----------------------------
dish_encoder = LabelEncoder()
df['Dish_Code'] = dish_encoder.fit_transform(df['dish_purchased'])

# -----------------------------
# 🔹 Ensure quantity exists
# -----------------------------
if 'quantity' not in df.columns:
    df['quantity'] = np.random.randint(1, 5, len(df))

# -----------------------------
# 🔹 Features & targets
# -----------------------------
# Price & Quantity prediction
X_price_qty = df[['Day', 'Month', 'Year', 'DayOfWeek', 'Dish_Code']]
y_amount = df['total_amount']
y_qty = df['quantity']

# Dish prediction
X_dish = df[['Day', 'Month', 'Year', 'DayOfWeek']]
y_dish = df['Dish_Code']

# Customers prediction
daily_customers = (
    df.groupby('date')['name']
    .nunique()
    .reset_index(name='unique_customers')
)
daily_customers['Day'] = daily_customers['date'].dt.day
daily_customers['Month'] = daily_customers['date'].dt.month
daily_customers['Year'] = daily_customers['date'].dt.year
daily_customers['DayOfWeek'] = daily_customers['date'].dt.dayofweek
X_cust = daily_customers[['Day', 'Month', 'Year', 'DayOfWeek']]
y_cust = daily_customers['unique_customers']

# -----------------------------
# 🔹 Train-test splits
# -----------------------------
X_train_pq, X_test_pq, y_train_price, y_test_price = train_test_split(
    X_price_qty, y_amount, test_size=0.2, shuffle=False
)
_, _, y_train_qty, y_test_qty = train_test_split(
    X_price_qty, y_qty, test_size=0.2, shuffle=False
)
X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
    X_dish, y_dish, test_size=0.2, shuffle=False
)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cust, y_cust, test_size=0.2, shuffle=False
)

# -----------------------------
# 🔹 Train models
# -----------------------------
print("🔹 Training LGBM models...")

# Price model
price_model = LGBMRegressor(
    n_estimators=400, learning_rate=0.05, max_depth=10, random_state=42
)
price_model.fit(X_train_pq, y_train_price)

# Quantity model
qty_model = LGBMRegressor(
    n_estimators=400, learning_rate=0.05, max_depth=10, random_state=42
)
qty_model.fit(X_train_pq, y_train_qty)

# Dish model
dish_model = LGBMClassifier(
    n_estimators=500, learning_rate=0.05, num_leaves=40, random_state=42
)
dish_model.fit(X_train_d, y_train_d)

# Customer model
customer_model = LGBMRegressor(
    n_estimators=400, learning_rate=0.05, max_depth=8, random_state=42
)
customer_model.fit(X_train_c, y_train_c)

# -----------------------------
# 🔹 Save models & encoder
# -----------------------------
joblib.dump(price_model, "111price_model.pkl")
joblib.dump(qty_model, "111qty_model.pkl")
joblib.dump(dish_model, "111dish_model.pkl")
joblib.dump(customer_model, "111customer_model.pkl")
joblib.dump(dish_encoder, "111dish_encoder.pkl")

print("✅ All models saved successfully!")

# -----------------------------
# 🔹 Predict for a specific date
# -----------------------------
new_date = pd.to_datetime("2025-11-01")

# Predict dishes for that date
X_new_dish = pd.DataFrame([{
    "Day": new_date.day,
    "Month": new_date.month,
    "Year": new_date.year,
    "DayOfWeek": new_date.dayofweek
}])
dish_probs = dish_model.predict_proba(X_new_dish)[0]
top_indices = dish_probs.argsort()[::-1]  # descending order for all dishes
all_dishes_codes = top_indices
all_dishes_names = dish_encoder.inverse_transform(all_dishes_codes)

# -----------------------------
# 🔹 Predict amount, quantity & sales for all dishes
# -----------------------------
results = []
total_sales = 0
for dish_code in all_dishes_codes:
    new_input_pq = pd.DataFrame({
        "Day": [new_date.day],
        "Month": [new_date.month],
        "Year": [new_date.year],
        "DayOfWeek": [new_date.dayofweek],
        "Dish_Code": [dish_code]
    })
    amount_pred = price_model.predict(new_input_pq)[0]
    qty_pred = qty_model.predict(new_input_pq)[0]
    total = amount_pred * qty_pred
    total_sales += total

    results.append({
        "Dish": dish_encoder.inverse_transform([dish_code])[0],
        "Predicted_Amount": round(amount_pred, 2),
        "Predicted_Quantity": int(round(qty_pred)),
        "Predicted_Sales": round(total, 2)
    })

pred_df = pd.DataFrame(results)

# -----------------------------
# 🔹 Predict expected customers
# -----------------------------
new_input_cust = pd.DataFrame([{
    "Day": new_date.day,
    "Month": new_date.month,
    "Year": new_date.year,
    "DayOfWeek": new_date.dayofweek
}])
predicted_customers = int(round(customer_model.predict(new_input_cust)[0]))

# -----------------------------
# 🔹 Display summary
# -----------------------------
print(f"\n📅 Prediction for {new_date.date()}")
print(f"👥 Expected Customers: {predicted_customers}")
print(f"💵 Total Sales from all dishes: ₹{round(total_sales,2)}")
print(pred_df.to_string(index=False))

# ---------------------------
# 🔹 Save prediction CSV
# -----------------------------
output_file = f"predictions_all_dishes_{new_date.date()}.csv"
pred_df.to_csv(output_file, index=False)
print(f"\n📁 Saved predictions to {output_file}")
