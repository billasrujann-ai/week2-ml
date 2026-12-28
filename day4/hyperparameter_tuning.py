import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from xgboost import XGBClassifier

X, y = make_classification(
    n_samples=3000,
    n_features=20,
    n_informative=10,
    n_redundant=4,
    weights=[0.95, 0.05],
    flip_y=0.01,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

neg_count = int((y_train == 0).sum())
pos_count = int((y_train == 1).sum())
scale_pos_weight = neg_count / max(pos_count, 1)

# 1. GridSearchCV (Random Forest)
rf_base = RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1)
grid_params = {
    'n_estimators': [100, 200],
    'max_depth': [6, 12, None],
    'min_samples_leaf': [1, 2, 4],
}

t0 = time.perf_counter()
grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=grid_params,
    cv=5,
    scoring='f1',
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)
grid_time = time.perf_counter() - t0

print("=== GridSearchCV (Random Forest) ===")
print(f"Best Params : {grid_search.best_params_}")
print(f"Best CV F1  : {grid_search.best_score_:.4f}")
print(f"Time Taken  : {grid_time:.2f} s")

grid_df = (
    pd.DataFrame(grid_search.cv_results_)[
        ['params', 'mean_test_score', 'std_test_score', 'rank_test_score']
    ]
    .sort_values('rank_test_score')
    .head(5)
)
print("\nTop 5 GridSearchCV Results:")
print(grid_df.to_string(index=False))

# 2. RandomizedSearchCV (Random Forest - wider range, n_iter=20)
rf_rand_params = {
    'n_estimators': [50, 100, 150, 200, 300, 400],
    'max_depth': [4, 6, 10, 15, 20, None],
    'min_samples_leaf': [1, 2, 4, 6, 8],
    'max_features': ['sqrt', 'log2', None],
}

t0 = time.perf_counter()
rand_rf = RandomizedSearchCV(
    estimator=rf_base,
    param_distributions=rf_rand_params,
    n_iter=20,
    cv=5,
    scoring='f1',
    random_state=42,
    n_jobs=-1,
)
rand_rf.fit(X_train, y_train)
rand_rf_time = time.perf_counter() - t0

print("\n=== RandomizedSearchCV (Random Forest) ===")
print(f"Best Params : {rand_rf.best_params_}")
print(f"Best CV F1  : {rand_rf.best_score_:.4f}")
print(f"Time Taken  : {rand_rf_time:.2f} s")

rand_rf_df = (
    pd.DataFrame(rand_rf.cv_results_)[
        ['params', 'mean_test_score', 'std_test_score', 'rank_test_score']
    ]
    .sort_values('rank_test_score')
    .head(5)
)
print("\nTop 5 RandomizedSearchCV (RF) Results:")
print(rand_rf_df.to_string(index=False))

# Bonus: RandomizedSearchCV (XGBoost)
xgb_base = XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1,
)
xgb_rand_params = {
    'n_estimators': [100, 200, 300, 400],
    'max_depth': [3, 4, 6, 8],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.7, 0.85, 1.0],
    'colsample_bytree': [0.7, 0.85, 1.0],
}

t0 = time.perf_counter()
rand_xgb = RandomizedSearchCV(
    estimator=xgb_base,
    param_distributions=xgb_rand_params,
    n_iter=20,
    cv=5,
    scoring='f1',
    random_state=42,
    n_jobs=-1,
)
rand_xgb.fit(X_train, y_train)
rand_xgb_time = time.perf_counter() - t0

print("\n=== Bonus: RandomizedSearchCV (XGBoost) ===")
print(f"Best Params : {rand_xgb.best_params_}")
print(f"Best CV F1  : {rand_xgb.best_score_:.4f}")
print(f"Time Taken  : {rand_xgb_time:.2f} s")

# Summary Comparison Table
print("\n=== Search Comparison Summary ===")
print(f"Grid RF     : best F1 {grid_search.best_score_:.4f} in {grid_time:.2f} s")
print(f"Random RF   : best F1 {rand_rf.best_score_:.4f} in {rand_rf_time:.2f} s")
print(f"Random XGB  : best F1 {rand_xgb.best_score_:.4f} in {rand_xgb_time:.2f} s")

# Pick overall best model based on CV F1 and evaluate ONCE on the test set
candidates = [
    ('RF GridSearch', grid_search.best_estimator_, grid_search.best_score_),
    ('RF RandomizedSearch', rand_rf.best_estimator_, rand_rf.best_score_),
    ('XGB RandomizedSearch', rand_xgb.best_estimator_, rand_xgb.best_score_),
]
best_name, best_model, best_cv_f1 = max(candidates, key=lambda x: x[2])

cv_check = cross_val_score(best_model, X_train, y_train, cv=5, scoring='f1', n_jobs=-1)
test_preds = best_model.predict(X_test)
test_proba = best_model.predict_proba(X_test)[:, 1]

print(f"\n=== Final Single Test-Set Evaluation: {best_name} ===")
print(f"5-Fold CV F1 Check : {cv_check.mean():.4f} +/- {cv_check.std():.4f}")
print(f"Test F1 Score      : {f1_score(y_test, test_preds):.4f}")
print(f"Test ROC-AUC       : {roc_auc_score(y_test, test_proba):.4f}")
print("\nTest Classification Report:")
print(classification_report(y_test, test_preds, digits=4, zero_division=0))