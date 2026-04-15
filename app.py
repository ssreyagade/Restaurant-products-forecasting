# app.py
from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import lightgbm as lgb

app = Flask(__name__)

# ==============================
# Configuration
# ==============================
CSV_PATH = 'customer_orders_expanded_2024_2025.csv'
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==============================
# Load saved models & encoder
# ==============================
price_model = joblib.load("111price_model.pkl")
qty_model = joblib.load("111qty_model.pkl")
dish_model = joblib.load("111dish_model.pkl")
customer_model = joblib.load("111customer_model.pkl")
dish_encoder = joblib.load("111dish_encoder.pkl")

# Load dataset for dashboard reference
df = pd.read_csv(CSV_PATH)
df['date'] = pd.to_datetime(df['date'], errors='coerce', dayfirst=True)
df = df.dropna(subset=['date'])
df = df.sort_values('date')

# ==============================
# Home Page
# ==============================
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

# ==============================
# Upload CSV File
# ==============================
@app.route("/upload", methods=["POST"])
def upload_file():
    if 'file' not in request.files:
        return "No file part", 400
    file = request.files['file']
    if file.filename == '':
        return "No selected file", 400
    file.save(CSV_PATH)
    return redirect(url_for('dashboard'))

# ==============================
# Dashboard Page
# ==============================
@app.route("/dashboard")
def dashboard():
    if not os.path.exists(CSV_PATH):
        return redirect(url_for('home'))

    df_dash = pd.read_csv(CSV_PATH)
    df_dash['date'] = pd.to_datetime(df_dash['date'], errors='coerce', dayfirst=True)
    df_dash = df_dash.dropna(subset=['date'])
    df_dash['month_name'] = df_dash['date'].dt.strftime('%B %Y')

    months = sorted(df_dash['month_name'].unique().tolist())
    months.insert(0, 'All')

    selected_month = request.args.get('month', 'All')
    if selected_month != 'All':
        df_dash = df_dash[df_dash['month_name'] == selected_month]

    total_sales = round(df_dash['total_amount'].sum(), 2)
    total_orders = len(df_dash)
    avg_sale = round(df_dash['total_amount'].mean(), 2)
    avg_discount = round(df_dash['Discount'].mean(), 2) if 'Discount' in df_dash.columns else 0

    top_payment = df_dash.groupby('payment_method')['total_amount'].sum().sort_values(ascending=False)
    top_method_name = top_payment.index[0] if not top_payment.empty else 'N/A'
    top_method_value = round(top_payment.values[0], 2) if not top_payment.empty else 0

    top_dish = df_dash['dish_purchased'].value_counts().idxmax() if not df_dash['dish_purchased'].empty else 'N/A'

    sales_per_day = {str(k.date()): v for k, v in df_dash.groupby('date')['total_amount'].sum().round(2).to_dict().items()}
    top_dishes = df_dash['dish_purchased'].value_counts().head(10).to_dict()
    payment_methods = df_dash['payment_method'].value_counts().to_dict()

    return render_template(
        'dashboard.html',
        months=months,
        selected_month=selected_month,
        total_sales=total_sales,
        total_orders=total_orders,
        avg_sale=avg_sale,
        avg_discount=avg_discount,
        top_method_name=top_method_name,
        top_method_value=top_method_value,
        top_dish=top_dish,
        sales_per_day=sales_per_day,
        top_dishes=top_dishes,
        payment_methods=payment_methods
    )

# ==============================
# Predict for selected date
# ==============================
@app.route("/predict_day", methods=["POST"])
def predict_day():
    date_str = request.form["date"]
    new_date = pd.to_datetime(date_str, dayfirst=True)

    X_new_dish = pd.DataFrame([{
        "Day": new_date.day,
        "Month": new_date.month,
        "Year": new_date.year,
        "DayOfWeek": new_date.dayofweek
    }])

    dish_probs = dish_model.predict_proba(X_new_dish)[0]
    top_indices = dish_probs.argsort()[::-1]
    all_dishes_codes = top_indices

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
            "Amount": round(amount_pred, 2),
            "Quantity": int(round(qty_pred)),
            "Sales": round(total, 2)
        })

    pred_df = pd.DataFrame(results).sort_values("Quantity", ascending=False)

    new_input_cust = pd.DataFrame([{
        "Day": new_date.day,
        "Month": new_date.month,
        "Year": new_date.year,
        "DayOfWeek": new_date.dayofweek
    }])
    predicted_customers = int(round(customer_model.predict(new_input_cust)[0]))
    top_dish = pred_df.iloc[0]["Dish"]

    result = {
        "input_date": date_str,
        "weekday": new_date.strftime("%A"),
        "expected_customers": predicted_customers,
        "total_sales": round(total_sales, 2),
        "top_dish": top_dish,
        "predicted_items": pred_df.to_dict(orient='records')
    }

    return render_template("output.html", result=result)

# ==============================
# 30-Day Forecast using LightGBM
# ==============================
@app.route("/forecast_30days")
def forecast_30days():
    df_forecast = pd.read_csv(CSV_PATH)
    df_forecast['date'] = pd.to_datetime(df_forecast['date'], errors='coerce', dayfirst=True)
    df_forecast = df_forecast.dropna(subset=['date'])
    df_forecast = df_forecast.sort_values('date')

    df_forecast['Day'] = df_forecast['date'].dt.day
    df_forecast['Month'] = df_forecast['date'].dt.month
    df_forecast['Year'] = df_forecast['date'].dt.year
    df_forecast['DayOfWeek'] = df_forecast['date'].dt.dayofweek

    dish_enc = LabelEncoder()
    df_forecast['Dish_Code'] = dish_enc.fit_transform(df_forecast['dish_purchased'].astype(str))

    X_dish = df_forecast[['Day', 'Month', 'Year', 'DayOfWeek']]
    y_dish = df_forecast['Dish_Code']

    X_price_qty = df_forecast[['Day', 'Month', 'Year', 'DayOfWeek', 'Dish_Code']]
    y_amount = df_forecast['total_amount']
    y_qty = df_forecast['quantity'] if 'quantity' in df_forecast.columns else np.random.randint(1,5,len(df_forecast))

    # Train LightGBM
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_dish, y_dish, test_size=0.2, shuffle=False)
    dish_model_lgb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, max_depth=8)
    dish_model_lgb.fit(X_train_d, y_train_d)

    X_train_pq, X_test_pq, y_train_price, y_test_price = train_test_split(X_price_qty, y_amount, test_size=0.2, shuffle=False)
    _, _, y_train_qty, y_test_qty = train_test_split(X_price_qty, y_qty, test_size=0.2, shuffle=False)

    price_model_lgb = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, max_depth=8)
    price_model_lgb.fit(X_train_pq, y_train_price)

    qty_model_lgb = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, max_depth=8)
    qty_model_lgb.fit(X_train_pq, y_train_qty)

    # Customer model
    daily_customers = df_forecast.groupby('date')['name'].nunique().reset_index(name='unique_customers')
    daily_customers['Day'] = daily_customers['date'].dt.day
    daily_customers['Month'] = daily_customers['date'].dt.month
    daily_customers['Year'] = daily_customers['date'].dt.year
    daily_customers['DayOfWeek'] = daily_customers['date'].dt.dayofweek

    X_cust = daily_customers[['Day','Month','Year','DayOfWeek']]
    y_cust = daily_customers['unique_customers']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cust, y_cust, test_size=0.2, shuffle=False)
    customer_model_lgb = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=6)
    customer_model_lgb.fit(X_train_c, y_train_c)

    # Forecast next 30 days
    today = pd.Timestamp.today().normalize()
    future_dates = [today + pd.Timedelta(days=i) for i in range(30)]
    all_forecasts = []

    for new_date in future_dates:
        new_input_dish = pd.DataFrame({
            'Day':[new_date.day],'Month':[new_date.month],
            'Year':[new_date.year],'DayOfWeek':[new_date.dayofweek]
        })
        probs = dish_model_lgb.predict_proba(new_input_dish)[0]
        top_indices = np.argsort(probs)[::-1]

        for dish_code in top_indices:
            new_input_pq = pd.DataFrame({
                'Day':[new_date.day],'Month':[new_date.month],
                'Year':[new_date.year],'DayOfWeek':[new_date.dayofweek],
                'Dish_Code':[dish_code]
            })
            amount_pred = price_model_lgb.predict(new_input_pq)[0]
            qty_pred = qty_model_lgb.predict(new_input_pq)[0]

            new_input_cust = pd.DataFrame({
                'Day':[new_date.day],'Month':[new_date.month],
                'Year':[new_date.year],'DayOfWeek':[new_date.dayofweek]
            })
            predicted_customers = int(round(customer_model_lgb.predict(new_input_cust)[0]))

            all_forecasts.append({
                "Date": new_date.date(),
                "Dish_Name": dish_enc.inverse_transform([dish_code])[0],
                "Predicted_Customers": predicted_customers,
                "Quantity": int(round(qty_pred)),
                "Total_Sales_₹": round(amount_pred*qty_pred,2),
                "Average_Sale_₹": round(amount_pred,2)
            })

    daily_summary = pd.DataFrame(all_forecasts)
    daily_summary['Date'] = pd.to_datetime(daily_summary['Date'])
    daily_summary.sort_values('Date', inplace=True)

    return render_template("forecast_30days.html", forecast=daily_summary.to_dict(orient='records'))

# ==============================
# Weekly sales placeholder
# ==============================


# ==============================
# Run Flask app
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
