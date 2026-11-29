import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Customer Churn", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("telco_clean.csv")


@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl"), joblib.load("model_columns.pkl")


df = load_data()
model, model_cols = load_model()

page = st.sidebar.radio("Page", ["Data Analysis", "Churn Prediction"])

if page == "Data Analysis":
    st.title("Customer Churn Analysis")
    st.caption("Telco Customer Churn dataset (Kaggle) - 7,043 customers")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Customers", f"{len(df):,}")
    c2.metric("Churn Rate", f"{(df['Churn'] == 'Yes').mean():.1%}")
    c3.metric("Average Tenure", f"{df['tenure'].mean():.0f} months")

    col = st.selectbox(
        "View churn by:",
        ["Contract", "InternetService", "PaymentMethod", "SeniorCitizen"],
    )
    pct = pd.crosstab(df[col], df["Churn"], normalize="index") * 100

    fig, ax = plt.subplots(figsize=(7, 4))
    pct.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title(f"Churn Rate by {col}")
    ax.set_ylabel("Percent (%)")
    plt.xticks(rotation=0)
    st.pyplot(fig)

else:
    st.title("Customer Churn Risk Prediction")
    st.caption("Enter a customer profile to estimate churn risk.")

    yn = ["No", "Yes"]
    svc = ["No", "Yes", "No internet service"]
    left, right = st.columns(2)

    with left:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", yn)
        partner = st.selectbox("Partner", yn)
        dependents = st.selectbox("Dependents",
