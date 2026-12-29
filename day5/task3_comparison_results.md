# Day 5 Part 2 — XGBoost, Tuning & Comparison

- **Imbalance handling:** `scale_pos_weight=0.902` (XGBoost) / `class_weight='balanced'` (LR, RF)
- **Best model:** **Logistic Regression (Tuned)** (`ROC-AUC = 0.7682`)
- **Business threshold (catch ≥75% churners):** `0.466` → Recall `0.750`, Precision `0.702`, F1 `0.725`

## Model Comparison (5-Fold Out-of-Fold CV)
| Model | CV ROC-AUC | CV F1 (@0.5) |
|---|---:|---:|
| Logistic Regression (Tuned) | 0.7682 | 0.7016 |
| Random Forest (Balanced) | 0.7350 | 0.6880 |
| XGBoost (scale_pos_weight) (Tuned) | 0.7596 | 0.7162 |

## Top 5 Features (Business Interpretation)
1. `num__is_month_to_month` — strong driver of customer retention/churn risk.
2. `cat__Contract_Two year` — strong driver of customer retention/churn risk.
3. `num__tenure` — strong driver of customer retention/churn risk.
4. `cat__Contract_Month-to-month` — strong driver of customer retention/churn risk.
5. `num__MonthlyCharges` — strong driver of customer retention/churn risk.

## Artifacts
- `day5/outputs/part2_roc_curves.png`
- `day5/outputs/part2_feature_importance.png`
