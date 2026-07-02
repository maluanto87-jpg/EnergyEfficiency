"""
app.py — Building Heating Load Predictor (Streamlit)

Trains a Linear Regression model at startup directly from
EnergyEfficiency.xlsx (matches EnergyEfficiency.ipynb — the UCI Energy
Efficiency dataset), avoiding any scikit-learn pickle version-mismatch
issues on deployment.

Run locally:
    streamlit run app.py

Deploy:
    Push app.py, EnergyEfficiency.xlsx, and requirements.txt to a GitHub repo,
    then deploy on https://share.streamlit.io (Streamlit Community Cloud).
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------
# Page config
# ---------------------------------------------------------------
st.set_page_config(
    page_title="Heating Load Predictor",
    page_icon="🏢",
    layout="centered",
)

DATA_FILENAME = "EnergyEfficiency.xlsx"  # place this file next to app.py when deploying

FEATURE_ORDER = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
TARGET = "Y1"  # Heating Load

FEATURE_LABELS = {
    "X1": "Relative Compactness",
    "X2": "Surface Area (m²)",
    "X3": "Wall Area (m²)",
    "X4": "Roof Area (m²)",
    "X5": "Overall Height (m)",
    "X6": "Orientation (2=N, 3=E, 4=S, 5=W)",
    "X7": "Glazing Area (fraction of floor area)",
    "X8": "Glazing Area Distribution (0-5)",
}

# ---------------------------------------------------------------
# Train model (cached so it only runs once per app session)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Training model...")
def train_model():
    df = pd.read_excel(DATA_FILENAME)
    df = df.dropna(axis=1, how="all")

    X = df[FEATURE_ORDER]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred),
    }
    return model, metrics

model, metrics = train_model()

# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.title("🏢 Building Heating Load Predictor")
st.write(
    "Predicts a building's **heating load** (energy needed for heating) "
    "from its architectural characteristics, using Linear Regression on "
    "the UCI Energy Efficiency dataset."
)

with st.expander("Model performance (on held-out test data)"):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{metrics['MAE']:.3f}")
    c2.metric("RMSE", f"{metrics['RMSE']:.3f}")
    c3.metric("MSE", f"{metrics['MSE']:.3f}")
    c4.metric("R² Score", f"{metrics['R2']:.3f}")

st.divider()

# ---------------------------------------------------------------
# Input form
# ---------------------------------------------------------------
st.subheader("Building Characteristics")

col1, col2 = st.columns(2)

with col1:
    x1 = st.number_input(FEATURE_LABELS["X1"], min_value=0.0, max_value=1.0, value=0.98, step=0.01)
    x2 = st.number_input(FEATURE_LABELS["X2"], min_value=0.0, value=514.5, step=0.1)
    x3 = st.number_input(FEATURE_LABELS["X3"], min_value=0.0, value=294.0, step=0.1)
    x4 = st.number_input(FEATURE_LABELS["X4"], min_value=0.0, value=110.25, step=0.1)

with col2:
    x5 = st.number_input(FEATURE_LABELS["X5"], min_value=0.0, value=7.0, step=0.1)
    x6 = st.selectbox(FEATURE_LABELS["X6"], options=[2, 3, 4, 5], index=0)
    x7 = st.number_input(FEATURE_LABELS["X7"], min_value=0.0, max_value=1.0, value=0.0, step=0.01)
    x8 = st.selectbox(FEATURE_LABELS["X8"], options=[0, 1, 2, 3, 4, 5], index=0)

st.divider()

# ---------------------------------------------------------------
# Predict
# ---------------------------------------------------------------
if st.button("🔍 Predict Heating Load", use_container_width=True, type="primary"):
    input_data = pd.DataFrame([[x1, x2, x3, x4, x5, x6, x7, x8]], columns=FEATURE_ORDER)

    prediction = model.predict(input_data)[0]

    st.subheader("Result")
    st.success(f"### Predicted Heating Load: {prediction:.2f}")

    with st.expander("See input summary"):
        st.dataframe(input_data.rename(columns=FEATURE_LABELS))

st.divider()
st.caption("Model: Linear Regression | Dataset: UCI Energy Efficiency Dataset")
