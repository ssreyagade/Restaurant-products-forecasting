# ================================================================
# 🧠 Predict top 50 dishes + amount + quantity + total sales + customers
# Model = LGBMRegressor (Fully Updated)
# ================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor
import joblib

# -----------------------------
# 🔹 Load dataset
# -----------------------------
df = pd.read_csv("customer_orders_expanded_2024_2025.csv")

# -----------------------------
# 🔹 Fix Date Parsing (IMPORTANT)
# -----------------------------
df['date'] = pd.to_datetime(df['date'], format='mixed', errors='coerce')
df = df.dropna(subset=['date'])   # remove invalid dates

# Sort by date
df = df.sort_values('date')

# Use last 365 days only
latest_date = df['date'].max()
train_start = latest_date - pd.Timedelta(days=365)
df = df[df['date'] >= train_start]

# -----------------------------
# 🔹 Extract date features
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
# 🔹 Features / Targets
# -----------------------------
X_dish = df[['Day', 'Month', 'Year', 'DayOfWeek']]
y_dish = df['Dish_Code']

X_price_qty = df[['Day', 'Month', 'Year', 'DayOfWeek', 'Dish_Code']]
y_amount = df['total_amount']

if 'quantity' not in df.columns:
    df['quantity'] = np.random.randint(1, 5, len(df))

y_qty = df['quantity']

# -----------------------------
# 🔹 Train-Test Splits
# -----------------------------
X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
    X_dish, y_dish, test_size=0.2, shuffle=False
)

X_train_pq, X_test_pq, y_train_amt, y_test_amt = train_test_split(
    X_price_qty, y_amount, test_size=0.2, shuffle=False
)

_, _, y_train_qty, y_test_qty = train_test_split(
    X_price_qty, y_qty, test_size=0.2, shuffle=False
)

# -----------------------------
# 🔹 Train Dish Prediction Model
# (Regression → gives scores for all dishes)
# -----------------------------
dish_model = LGBMRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=-1,
    num_leaves=40
)
dish_model.fit(X_train_d, y_train_d)

# -----------------------------
# 🔹 Train Amount Model
# -----------------------------
price_model = LGBMRegressor(
    n_estimators=400,
    learning_rate=0.05
)
price_model.fit(X_train_pq, y_train_amt)

# -----------------------------
# 🔹 Train Quantity Model
# -----------------------------
qty_model = LGBMRegressor(
    n_estimators=400,
    learning_rate=0.05
)
qty_model.fit(X_train_pq, y_train_qty)

# -----------------------------
# 🔹 Train Customer Model
# -----------------------------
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

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cust, y_cust, test_size=0.2, shuffle=False
)

cust_model = LGBMRegressor()
cust_model.fit(X_train_c, y_train_c)

# -----------------------------
# 🔹 Predict for a New Date
# -----------------------------
new_date = pd.to_datetime("2025-11-01")

input_features = {
    "Day": new_date.day,
    "Month": new_date.month,
    "Year": new_date.year,
    "DayOfWeek": new_date.dayofweek
}

X_new_dish = pd.DataFrame([input_features])

# Predict dish scores
dish_scores = dish_model.predict(X_new_dish)

# Get top 50 dishes
top_indices = np.argsort(dish_scores)[::-1][:50]
top_dishes = dish_encoder.inverse_transform(top_indices)

# -----------------------------
# 🔹 Predict amount & quantity for each dish
# -----------------------------
results = []
total_sales = 0

for dish_code in top_indices:
    row = pd.DataFrame([{**input_features, "Dish_Code": dish_code}])

    amount_pred = price_model.predict(row)[0]
    qty_pred = qty_model.predict(row)[0]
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
# 🔹 Predict Customers
# -----------------------------
X_new_cust = pd.DataFrame([input_features])
pred_customers = int(round(cust_model.predict(X_new_cust)[0]))

# -----------------------------
# 🔹 Save all PKL models
# -----------------------------
joblib.dump(dish_model, "dish_model_lgbm.pkl")
joblib.dump(price_model, "price_model_lgbm.pkl")
joblib.dump(qty_model, "qty_model_lgbm.pkl")
joblib.dump(cust_model, "cust_model_lgbm.pkl")
joblib.dump(dish_encoder, "dish_encoder.pkl")

print("✅ Models saved successfully!")

# -----------------------------
# 🔹 Final Output
# -----------------------------
print(f"\n📅 Prediction Date: {new_date.date()}")
print(pred_df)
print(f"\n👥 Expected Customers: {pred_customers}")
print(f"💵 Predicted Total Sales: ₹{round(total_sales, 2)}")
