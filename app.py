import streamlit as st
import pandas as pd
import joblib
st.set_page_config(
    page_title="Walmart Sales Forecasting",
    page_icon="📈",
    layout="wide"
)
model = joblib.load("sales_forecasting_model.pkl")
st.title("📈 Walmart Sales Forecasting System")
st.markdown("""
Predict future weekly Walmart sales using the trained Machine Learning model.
Enter the required information below and click **Predict Sales**.
""")
st.sidebar.header("Enter Store Details")
store = st.sidebar.number_input("Store Number", min_value=1, max_value=45, value=1)
holiday = st.sidebar.selectbox(
    "Holiday Flag",
    [0,1],
    format_func=lambda x: "Holiday" if x==1 else "Non-Holiday"
)
temperature = st.sidebar.number_input(
    "Temperature",
    value=70.0
)
fuel = st.sidebar.number_input(
    "Fuel Price",
    value=3.5
)
cpi = st.sidebar.number_input(
    "CPI",
    value=220.0
)
unemployment = st.sidebar.number_input(
    "Unemployment",
    value=7.0
)
year = st.sidebar.number_input(
    "Year",
    min_value=2010,
    max_value=2035,
    value=2012
)
month = st.sidebar.slider(
    "Month",
    1,
    12,
    1
)
quarter = st.sidebar.slider(
    "Quarter",
    1,
    4,
    1
)
week = st.sidebar.slider(
    "Week",
    1,
    53,
    1
)
lag1 = st.sidebar.number_input(
    "Previous Week Sales (Lag 1)",
    value=500000.0
)
lag4 = st.sidebar.number_input(
    "Previous 4 Weeks Sales (Lag 4)",
    value=500000.0
)
rolling = st.sidebar.number_input(
    "Rolling Mean (4 Weeks)",
    value=500000.0
    )
if st.button("Predict Weekly Sales"):
    data = pd.DataFrame({
        "Store":[store],
        "Holiday_Flag":[holiday],
        "Temperature":[temperature],
        "Fuel_Price":[fuel],
        "CPI":[cpi],
        "Unemployment":[unemployment],
        "Year":[year],
        "Month":[month],
        "Quarter":[quarter],
        "Week":[week],
        "Lag_1":[lag1],
        "Lag_4":[lag4],
        "Rolling_Mean_4":[rolling]
    })
    prediction = model.predict(data)
    st.success(
        f"Predicted Weekly Sales : ₹ {prediction[0]:,.2f}"
    )
st.markdown("---")
st.caption("Developed using Streamlit and Machine Learning")
