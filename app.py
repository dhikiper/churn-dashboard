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
        dependents = st.selectbox("Dependents", yn)
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone Service", yn)
        multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    with right:
        security = st.selectbox("Online Security", svc)
        backup = st.selectbox("Online Backup", svc)
        device = st.selectbox("Device Protection", svc)
        support = st.selectbox("Tech Support", svc)
        stv = st.selectbox("Streaming TV", svc)
        smovie = st.selectbox("Streaming Movies", svc)
        paperless = st.selectbox("Paperless Billing", yn)
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)

    if st.button("Predict"):
        row = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multi,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": device,
            "TechSupport": support,
            "StreamingTV": stv,
            "StreamingMovies": smovie,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": monthly * tenure,
        }
        service_cols = [
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies",
        ]
        row["NumServices"] = sum(row[k] == "Yes" for k in service_cols)

        x = pd.get_dummies(pd.DataFrame([row]))
        x = x.reindex(columns=model_cols, fill_value=0)

        score = model.predict_proba(x)[0][1]
        st.metric("Churn Risk Score", f"{score:.0%}")
        st.progress(float(score))
        if score >= 0.5:
            st.error("High risk: consider a promotion or a contract offer.")
        else:
            st.success("Low risk.")
        st.caption(
            "Note: this is a risk score, not a calibrated probability. "
            "Total charges are estimated as monthly charges x tenure."
        )
