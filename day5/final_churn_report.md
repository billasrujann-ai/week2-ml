# Week 2 Day 5 — One-Page Customer Churn Report

## 1. Problem
Predict customer churn early so retention teams can intervene before revenue is lost, prioritizing ranking quality (ROC-AUC) and catching at least 75% of churners.

## 2. Data
Synthetic Telco-style churn dataset (2,000 rows, 8 columns, 0 duplicates, 15 missing `TotalCharges`). Stratified 80/20 split (`churn_train.csv`: (1600, 6), `churn_test.csv`: (400, 6)); test set stayed untouched until final evaluation.

## 3. Method
Engineered leak-free features (`tenure_group`, `spend_per_month`, `service_count`, `charge_ratio`, `is_month_to_month`) inside `ColumnTransformer` + `Pipeline`. Compared Dummy, Logistic Regression, Random Forest, and tuned XGBoost using 5-fold CV; selected tuned Logistic Regression (CV ROC-AUC 0.7682).

## 4. Results (Single Held-Out Test Evaluation)
- **ROC-AUC:** `0.7499`
- **F1 (@0.50):** `0.6921` | **Confusion Matrix (@0.50):** `[[126, 64], [65, 145]]`
- **F1 (@0.466):** `0.7146` | **Confusion Matrix (@0.466):** `[[114, 76], [51, 159]]`
- **Saved Artifact:** `day5\artifacts\churn_model.joblib`

## 5. Limitations
Trained on a synthetic Telco-style dataset with a limited set of service columns; real-world billing cycles, payment methods, and support tickets would improve calibration.

## 6. Recommendations
Target month-to-month and low-tenure customers with onboarding check-ins and annual contract incentives using the `0.466` recall-oriented threshold, and re-score batches via `day5/predict_new.py`.

## Bonus: SHAP Explanations (3 Individual Test Predictions)
- `shap` package was not installed in the active environment; linear log-odds contributions from the fitted Logistic Regression pipeline can be inspected via `coef_ * X_transformed`.
