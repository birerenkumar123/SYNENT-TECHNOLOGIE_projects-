import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

st.set_page_config(
    page_title="Tesla Stock Volume Predictor",
    page_icon="📈",
    layout="wide",
)

MODEL_PATH = "bagging_regressor_model.pkl"
SCALER_PATH = "scaler.pkl"
DATA_PATH = "TESLA.csv"
FEATURE_COLS = ["Open", "High", "Low", "Close", "Adj Close"]


@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


@st.cache_data
def load_dataset():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    median_vol = df["Volume"].median()
    df["volume_category"] = np.where(df["Volume"] <= median_vol, "low", "high")
    return df, median_vol


st.title("Tesla Stock Market — Volume Prediction & EDA")
st.caption("Streamlit app wired to `bagging_regressor_model.pkl`, `scaler.pkl`, and `TESLA.csv`.")

try:
    model, scaler = load_artifacts()
    artifacts_loaded = True
except FileNotFoundError as exc:
    artifacts_loaded = False
    st.warning(f"Missing model/scaler file: `{exc.filename}`. Place it next to `app.py` to run predictions.")

try:
    df, median_vol = load_dataset()
    data_loaded = True
except FileNotFoundError:
    data_loaded = False
    st.warning("`TESLA.csv` not found next to `app.py`. Dataset tabs will be disabled.")

tab_predict, tab_eda, tab_eval = st.tabs(["Predict Volume", "EDA & Trends", "Model Evaluation"])

# --- Tab 1: Single-day prediction ---
with tab_predict:
    st.subheader("Predict Trading Volume")
    col1, col2, col3 = st.columns(3)
    with col1:
        open_val = st.number_input("Open", min_value=0.0, value=280.0, step=0.5, format="%.6f")
        high_val = st.number_input("High", min_value=0.0, value=288.0, step=0.5, format="%.6f")
    with col2:
        low_val = st.number_input("Low", min_value=0.0, value=272.0, step=0.5, format="%.6f")
        close_val = st.number_input("Close", min_value=0.0, value=278.0, step=0.5, format="%.6f")
    with col3:
        adj_close_val = st.number_input("Adj Close", min_value=0.0, value=278.0, step=0.5, format="%.6f")

    if st.button("Predict Volume", type="primary", disabled=not artifacts_loaded):
        input_df = pd.DataFrame(
            [[open_val, high_val, low_val, close_val, adj_close_val]],
            columns=FEATURE_COLS,
        )
        scaled_input = scaler.transform(input_df)
        pred_vol = float(model.predict(scaled_input)[0])

        st.metric("Predicted Volume", f"{pred_vol:,.0f}")
        if data_loaded:
            category = "high" if pred_vol > median_vol else "low"
            st.write(f"Category vs. dataset median ({median_vol:,.0f}): **`{category}`**")

# --- Tab 2: EDA & Trends ---
with tab_eda:
    if not data_loaded:
        st.info("Upload or place `TESLA.csv` in the working directory to view EDA.")
    else:
        st.subheader("Dataset Overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", len(df))
        c2.metric("Missing Values", int(df.isna().sum().sum()))
        c3.metric("Min Volume", f"{int(df['Volume'].min()):,}")
        c4.metric("Max Volume", f"{int(df['Volume'].max()):,}")

        st.dataframe(df.tail(20), use_container_width=True)

        st.subheader("Volume Over Time (by Median Category)")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.lineplot(data=df, x="Date", y="Volume", hue="volume_category", ax=ax)
        ax.set_title("Tesla Volume Over Time")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Feature Distributions")
        selected_col = st.selectbox("Column", FEATURE_COLS + ["Volume"])
        fig_dist, (ax_hist, ax_box) = plt.subplots(1, 2, figsize=(10, 3.5))
        sns.histplot(df[selected_col], kde=True, ax=ax_hist)
        ax_hist.set_title(f"{selected_col} Histogram")
        sns.boxplot(x=df[selected_col], ax=ax_box)
        ax_box.set_title(f"{selected_col} Boxplot")
        plt.tight_layout()
        st.pyplot(fig_dist)
        plt.close(fig_dist)

# --- Tab 3: Evaluation on TESLA.csv ---
with tab_eval:
    if not (data_loaded and artifacts_loaded):
        st.info("Both `TESLA.csv` and the saved pickle files are required for evaluation.")
    else:
        X = df[FEATURE_COLS]
        y_true = df["Volume"]
        X_scaled = scaler.transform(X)
        y_pred = model.predict(X_scaled)

        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"{mae:,.2f}")
        m2.metric("MSE", f"{mse:,.2f}")
        m3.metric("RMSE", f"{rmse:,.2f}")
        m4.metric("R² (y_true, y_pred)", f"{r2:.4f}")

        results = pd.DataFrame({
            "Date": df["Date"],
            "Actual_Volume": y_true,
            "Predicted_Volume": y_pred,
            "Error": y_true - y_pred,
        })
        st.dataframe(results.tail(25), use_container_width=True)