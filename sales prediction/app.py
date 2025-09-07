import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from xgboost import XGBRegressor
from datetime import datetime

# Load model and encoders
@st.cache_resource
def load_model_and_encoders():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_encoders.pkl", "rb") as f:
        label_encoders = pickle.load(f)
    return model, label_encoders

# Load dataset
@st.cache_data
def load_dataset():
    df = pd.read_csv("final_dataset.csv", parse_dates=["order_date"])
    return df

# Selected features
selected_features = [
    "category", "sub-category", "product_name", "order_year", "is_weekend", "year_month", "order_day",
    "rolling_7d_sales", "rolling_15d_sales", "rolling_1m_sales", "cumulative_sales_city",
    "cumulative_sales_prod_month", "lag_1d_sales", "lag_7d_sales", "lag_1d_delivery_time",
    "lag_30d_cum_sales_product", "lag_1d_sales_product", "lag_1d_sales_city"
]

# Prediction logic
def predict_sales_trend(model, df, product_name_str, start_date, end_date, encoder_dict):
    # Convert to datetime (supporting date object input)
    if isinstance(start_date, datetime):
        start = start_date
    else:
        start = datetime.combine(start_date, datetime.min.time())

    if isinstance(end_date, datetime):
        end = end_date
    else:
        end = datetime.combine(end_date, datetime.min.time())

    # Generate date range
    date_range = pd.date_range(start=start, end=end, freq='D')

    product_df = df[df['product_name_original'] == product_name_str].copy()
    if product_df.empty:
        st.error("❌ Product not found in data!")
        return

    product_encoded = product_df['product_name'].iloc[0]

    pred_df = pd.DataFrame({'order_date': date_range})
    pred_df['order_year'] = pred_df['order_date'].dt.year
    pred_df['order_month'] = pred_df['order_date'].dt.month
    pred_df['order_day'] = pred_df['order_date'].dt.day
    pred_df['year_month'] = pred_df['order_date'].dt.to_period('M').astype(str)
    pred_df['year_month'] = pred_df['year_month'].astype('category').cat.codes
    pred_df['is_weekend'] = pred_df['order_date'].dt.dayofweek.isin([5, 6]).astype(int)

    pred_df['product_name'] = product_encoded
    pred_df['category'] = product_df['category'].iloc[0]
    pred_df['sub-category'] = product_df['sub-category'].iloc[0]
    pred_df['cumulative_sales_city'] = product_df['cumulative_sales_city'].median()

    rolling_features = [
        'order_date', 'rolling_7d_sales', 'rolling_15d_sales', 'rolling_1m_sales',
        'cumulative_sales_prod_month', 'lag_1d_sales', 'lag_7d_sales', 'lag_1d_delivery_time',
        'lag_30d_cum_sales_product', 'lag_1d_sales_product', 'lag_1d_sales_city'
    ]
    df_temp = df.drop(columns=['product_name_original'], errors='ignore')
    rolling_df = df_temp[rolling_features].drop_duplicates(subset=['order_date'])

    merged = pred_df.merge(rolling_df, on='order_date', how='left')
    for feat in rolling_features[1:]:
        merged[feat] = merged[feat].fillna(method='ffill')

    X_pred = merged[selected_features]
    log_preds = model.predict(X_pred)
    actual_preds = np.expm1(log_preds)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(pred_df['order_date'], actual_preds, marker='o', color='green')
    ax.set_title(f"📈 Sales Forecast for '{product_name_str}'")
    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted Sales")
    ax.grid(True)

    st.pyplot(fig)
    st.dataframe(pd.DataFrame({'Date': pred_df['order_date'], 'Predicted Sales': actual_preds.round(2)}))

# ----------------- STREAMLIT APP ------------------

st.set_page_config(page_title="🛍️ Sales Forecast App", layout="wide")

st.title("📊 Predict Future Sales Trends")
st.write("Select a product and date range to forecast future sales.")

model, label_encoders = load_model_and_encoders()
df = load_dataset()

# Reverse product_name encoding
reverse_product_map = dict(zip(
    range(len(label_encoders['product_name'].classes_)),
    label_encoders['product_name'].classes_
))
df['product_name_original'] = df['product_name'].map(reverse_product_map)

# Sidebar Inputs
with st.sidebar:
    st.header("🛠️ Input Settings")

    product_list = sorted(df['product_name_original'].unique())
    selected_product = st.selectbox("🔍 Choose Product", product_list)

    min_date = df['order_date'].min().date()
    today = datetime.today().date()
    default_start = min_date
    default_end = today + pd.Timedelta(days=30)  # Future default

    start_date = st.date_input("📅 Prediction Start Date", value=default_start, min_value=min_date)
    end_date = st.date_input("📅 Prediction End Date", value=default_end, min_value=min_date)

    if st.button("🔮 Predict Sales"):
        if start_date > end_date:
            st.error("❌ End date must be after start date.")
        else:
            with st.spinner("Generating prediction..."):
                predict_sales_trend(
                    model=model,
                    df=df,
                    product_name_str=selected_product,
                    start_date=start_date,
                    end_date=end_date,
                    encoder_dict=label_encoders['product_name']
                )
