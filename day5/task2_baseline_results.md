# Day 5 Task 2 — Baseline Results (5-Fold Stratified CV)

Engineered features: `tenure_group`, `spend_per_month`, `service_count`, `charge_ratio`, `is_month_to_month`.
Held-out `day5/churn_test.csv` was NOT touched.

| Model | CV ROC-AUC | CV F1 |
|---|---:|---:|
| Dummy Classifier (stratified) | 0.4986 | 0.5255 |
| Logistic Regression | 0.7674 | 0.7173 |
| Random Forest | 0.7364 | 0.6920 |
