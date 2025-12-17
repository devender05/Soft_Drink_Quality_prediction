# app.py - Profitable Product Predictor

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib

# ---------------- Page Config ----------------
st.set_page_config(page_title="Profit Predictor", page_icon="💰")
st.title("Will This Product Be Profitable?")
st.write("Predict if a product/order will make money using your sales data")

# ---------------- Load Model ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "profit_model.pkl")

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found! Please run train.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)
st.success("✅ Model loaded successfully")

st.markdown("---")

# ---------------- Input Form ----------------
st.subheader("Enter Product / Order Details")

col1, col2 = st.columns(2)

with col1:
    units_sold = st.number_input("Units Sold", min_value=1, value=150)
    revenue = st.number_input("Revenue ($)", min_value=0.0, value=2000.0)
    cogs = st.number_input("Cost of Goods Sold ($)", min_value=0.0, value=1500.0)

with col2:
    category = st.selectbox(
        "Category",
        ["Coffee", "Tea", "Soft Drink", "Energy Drink", "Juice", "Water"]
    )
    company = st.text_input("Company (e.g. Coca-Cola)", "Coca-Cola")

# ---------------- Single Sample ----------------
sample = pd.DataFrame([{
    "Units Sold": units_sold,
    "Revenue": revenue,
    "Cost of Goods Sold": cogs,
    "is_coke": 1 if "coca" in company.lower() else 0,
    "category_length": len(category)
}])

# ---------------- CSV Upload ----------------
st.markdown("---")
uploaded_file = st.file_uploader(
    "Or upload your CSV for batch prediction",
    type="csv"
)

if uploaded_file is not None:
    df_input = pd.read_csv(uploaded_file)

    df_input["is_coke"] = df_input["Company"].str.lower().str.contains(
        "coca", na=False
    ).astype(int)
    df_input["category_length"] = df_input["Category"].astype(str).str.len()

    df_input = df_input[
        ["Units Sold", "Revenue", "Cost of Goods Sold", "is_coke", "category_length"]
    ]
else:
    df_input = sample

# ---------------- Prediction ----------------
if st.button("Predict Profitability", type="primary"):
    predictions = model.predict(df_input)
    probabilities = model.predict_proba(df_input)[:, 1]

    result_df = df_input.copy()
    result_df["Prediction"] = [
        "Profitable" if p == 1 else "Loss-Making" for p in predictions
    ]
    result_df["Confidence"] = probabilities.round(4)

    st.markdown("---")

    # ---------- Result Message ----------
    if len(result_df) == 1:
        if predictions[0] == 1:
            st.success(
                f"💰 PROFITABLE (Confidence: {probabilities[0]:.1%})"
            )
        else:
            st.error(
                f"❌ LOSS-MAKING (Confidence: {(1 - probabilities[0]):.1%})"
            )
    else:
        st.success(
            f"{(predictions == 1).sum()} out of {len(predictions)} products are Profitable"
        )

    # ---------- Table ----------
    st.dataframe(result_df)

    # ---------- Charts (only for multiple records) ----------
    if len(result_df) > 1:

        # Bar Chart
        st.subheader("Prediction Count (Bar Chart)")
        st.bar_chart(result_df["Prediction"].value_counts())

        # ✅ Pie Chart (CORRECT & SAFE)
        st.subheader("Profitability Distribution (Pie Chart)")
        pie_data = result_df["Prediction"].value_counts()

        fig, ax = plt.subplots()
        ax.pie(
            pie_data.values,
            labels=pie_data.index,
            autopct="%1.1f%%",
            startangle=90
        )
        ax.axis("equal")
        ax.set_title("Profitable vs Loss-Making Products")

        st.pyplot(fig)
        # 📊 Scatter Plot
        st.subheader("Revenue vs Units Sold (Scatter Plot)")

        fig2, ax2 = plt.subplots()
        colors = result_df["Prediction"].map(
            {"Profitable": "green", "Loss-Making": "red"}
        )

        ax2.scatter(
            result_df["Revenue"],
            result_df["Units Sold"],
            c=colors,
            s=80,
            alpha=0.7
        )

        ax2.set_xlabel("Revenue ($)")
        ax2.set_ylabel("Units Sold")
        ax2.set_title("Revenue vs Units Sold by Profitability")

        st.pyplot(fig2)
