# Week 2 — Machine Learning (`week2-ml`)

Hands-on daily Machine Learning experiments, end-to-end pipelines, tuning workflows, and the Day 5 Customer Churn prediction project built with Python, `scikit-learn`, `XGBoost`, `joblib`, and `Matplotlib`.

## Repository Structure & Day-by-Day Breakdown

### Day 1 — Core Models, Regularization, Leakage & Overfitting
* **`day1/newmain.py`** — Initial ML practice script.
* **`day1/linear_ridge_lasso.py`** — Linear regression with Ridge (L2) and Lasso (L1) regularization experiments.
* **`day1/logistic_regression_probabilities.py`** — Classification probability outputs and decision threshold exploration (`threshold_vs_positives.png`).
* **`day1/overfitting_experiment.py`** — Model complexity vs generalization study (`depth_vs_accuracy.png`).
* **`day1/cross_validation_leakage.py`** — Demonstrating data leakage pitfalls and proper cross-validation discipline.

### Day 2 — Trees, Gradient Boosting & Unsupervised Clustering
* **`day2/decision_tree_wine.py`** — Decision tree classification on the Wine dataset (`wine_decision_tree.png`).
* **`day2/xgboost_breast_cancer.py`** — XGBoost classification and feature importance analysis (`xgboost_feature_importance.png`).
* **`day2/kmeans_clustering.py`** — K-Means clustering experiments, Elbow/Silhouette diagnostics, and segment visualizations (`kmeans_clusters.png`, `kmeans_elbow_silhouette.png`, `mall_customers_clusters.png`).

### Day 3 — Preprocessing, Feature Engineering & Pipelines
* **`day3/preprocessing_imputing_encoding.py`** — Missing-value imputation and categorical encoding workflows.
* **`day3/feature_scaling_comparison.py`** — Comparing scaling strategies across numeric features.
* **`day3/feature_engineering.py`** — Domain feature transformations (including log transforms such as `total_spend_log1p_comparison.png`).
* **`day3/pipeline_column_transformer.py`** — End-to-end `ColumnTransformer` + `Pipeline` construction.
* **`day3/churn_pipeline.joblib`** — Saved Day 3 churn pipeline artifact.

### Day 4 — Metrics, ROC/PR Curves & Hyperparameter Tuning
* **`day4/regression_metrics.py`** — Regression error metrics and residual diagnostics (`regression_diagnostics.png`).
* **`day4/imbalanced_metrics.py`** — Precision/recall trade-offs on imbalanced datasets (`pr_curves_comparison.png`).
* **`day4/roc_auc_threshold_analysis.py`** — ROC-AUC evaluation and probability threshold selection (`roc_curves_comparison.png`).
* **`day4/hyperparameter_tuning.py`** — Systematic model tuning workflows.

### Day 5 — End-to-End Customer Churn Project (Part 1 & Part 2)
* **EDA & Split:** `day5/task1_eda.py`, `day5/task1_eda_notes.md`, `day5/churn_train.csv` (1,600 rows), `day5/churn_test.csv` (400 rows), and 5 charts under `day5/outputs/eda_*.png`.
* **Baselines & Feature Engineering:** `day5/task2_features_baselines.py` and `day5/task2_baseline_results.md` (5-fold CV results for Dummy, Logistic Regression, and Random Forest).
* **XGBoost, Tuning & Comparison:** `day5/task3_xgboost_tuning.py`, `day5/task3_comparison_results.md`, `day5/outputs/part2_roc_curves.png`, and `day5/outputs/part2_feature_importance.png`.
* **Final Evaluation, Packaging & Inference:** `day5/churn_pipeline_utils.py`, `day5/task4_final_eval_report.py`, `day5/predict_new.py`, `day5/artifacts/churn_model.joblib`, `day5/final_churn_report.md`, and `day5/predictions.csv`.

## Day 5 Highlights
* **5-Fold CV Comparison:** Tuned `LogisticRegression` (**0.7682** ROC-AUC) vs Tuned `XGBoost` (**0.7596** ROC-AUC, **0.7162** F1 @0.50) vs Balanced `RandomForest` (**0.7350** ROC-AUC).
* **Held-Out Test Evaluation (`day5/churn_test.csv`):**
  * **ROC-AUC:** `0.7499`
  * **F1 (@0.50):** `0.6921` (`[[126, 64], [65, 145]]`)
  * **F1 (@0.466 business threshold):** `0.7146` (`[[114, 76], [51, 159]]`, ~75.7% churner recall)

## How to Run Day 5
```powershell
python day5/task1_eda.py
python day5/task2_features_baselines.py
python day5/task3_xgboost_tuning.py
python day5/task4_final_eval_report.py
python day5/predict_new.py --input day5/churn_test.csv --output day5/predictions.csv