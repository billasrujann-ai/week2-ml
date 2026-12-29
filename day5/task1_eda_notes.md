# Day 5 Task 1 — Data & EDA Notes

- **Dataset:** `synthetic_telco_churn (generated in-memory)` | Shape: `(2000, 8)` | Duplicates: `0`
- **Target (Churn):** `{1: 1051, 0: 949}` (positive rate: `0.5255`)
- **Held-out split:** `day5/churn_train.csv` (1600, 7), `day5/churn_test.csv` (400, 7) (untouched until final step)

## Assumptions & Metric Selection
- **Primary metric:** **ROC-AUC** (handles class imbalance and evaluates ranking across all thresholds).
- **Secondary metric:** **F1-score** (balances precision and recall once a business threshold is selected).
- **Assumptions:** ID columns carry no predictive signal; missing values will be imputed inside a leak-free Pipeline.