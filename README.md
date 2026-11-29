# Customer Churn Analysis & Prediction

An interactive dashboard that analyzes and predicts which telecom customers are likely to cancel their subscription.

**Live demo:** https://churn-dashboard-data-science-1.streamlit.app/
**Kaggle notebook:** https://www.kaggle.com/code/dhikipernando/telco-customer-churn-analysis

## Objective
Help a retention team identify at-risk customers early, so they can be offered a promotion or a contract upgrade before they leave.

## Dataset
Telco Customer Churn (Kaggle, by BlastChar): 7,043 customers, 21 columns, 26.5% churn rate.

## Process
1. **Data cleaning:** converted `TotalCharges` from text to numeric; the 11 missing values belong to brand-new customers (tenure = 0) and were filled with 0.
2. **Exploratory data analysis:** churn patterns by contract, tenure, internet service, and payment method.
3. **Feature engineering:** created `NumServices` (count of add-on services per customer).
4. **Modeling:** compared Logistic Regression and Random Forest using class weighting to handle imbalance.
5. **Deployment:** built a two-page Streamlit app and deployed it on Streamlit Community Cloud.

## Key Findings
- Month-to-month contracts have the highest churn.
- Customers with short tenure are more likely to churn.
- Fiber optic users account for the most churned customers.

## Model Results
| Model | Churn Recall | ROC-AUC | Accuracy |
|---|---|---|---|
| Logistic Regression | 0.78 | 0.841 | 0.74 |
| Random Forest | 0.48 | 0.821 | 0.78 |

Logistic Regression was selected because it detects far more churners (recall 0.78 vs 0.48). Random Forest has higher accuracy, but accuracy is misleading on imbalanced data (only 26.5% of customers churn).

## Dashboard Pages
- **Data Analysis:** key metrics and churn breakdown by category.
- **Churn Prediction:** enter a customer profile and get a churn risk score.

## Tech Stack
Python, pandas, NumPy, scikit-learn, matplotlib, Streamlit

## Limitations
- The dataset is historical and does not include competitor activity or service quality.
- Findings show correlation, not causation.
- The risk score is not a calibrated probability because class weighting was used during training.
- `TotalCharges` in the prediction page is estimated as monthly charges × tenure.
