from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

OUT_DIR = Path(__file__).resolve().parent

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
)

configs = [
    (0.3, 300),
    (0.1, 1000),
    (0.03, 2500),
]

results = []
best_model = None
best_acc = -1.0

for lr, n_est in configs:
    model = XGBClassifier(
        n_estimators=n_est,
        learning_rate=lr,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    y_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    best_iter = model.best_iteration

    results.append({
        "learning_rate": lr,
        "best_iteration": best_iter,
        "test_accuracy": round(test_acc, 4),
    })

    if test_acc > best_acc:
        best_acc = test_acc
        best_model = model

results_df = pd.DataFrame(results)
print("=== XGBoost Learning Rate Comparison ===")
print(results_df.to_string(index=False))

imp_df = (
    pd.DataFrame({
        "Feature": data.feature_names,
        "Importance": best_model.feature_importances_,
    })
    .sort_values("Importance", ascending=False)
    .reset_index(drop=True)
)

print("\n=== Top 10 Most Important Features (Best Model) ===")
print(imp_df.head(10).to_string(index=False))

top_10 = imp_df.head(10).iloc[::-1]
plt.figure(figsize=(9, 5.5))
plt.barh(top_10["Feature"], top_10["Importance"])
plt.title("XGBoost Top 10 Feature Importances (Breast Cancer)")
plt.xlabel("Importance Score")
plt.tight_layout()
plot_path = OUT_DIR / "xgboost_feature_importance.png"
plt.savefig(plot_path, dpi=150)
print(f"\nSaved plot: {plot_path}")



from sklearn.model_selection import GridSearchCV

grid_xgb = GridSearchCV(
    estimator=XGBClassifier(eval_metric="logloss", random_state=42),
    param_grid={
        "max_depth": [2, 3, 4, 6],
        "n_estimators": [50, 100, 150, 200],
    },
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_xgb.fit(X_train_full, y_train_full)

best_xgb = grid_xgb.best_estimator_
test_acc = accuracy_score(y_test, best_xgb.predict(X_test))
print("\n=== XGBoost GridSearchCV Bonus ===")
print("Best Params:", grid_xgb.best_params_)
print(f"Best 5-Fold CV Accuracy: {grid_xgb.best_score_:.4f}")
print(f"Holdout Test Accuracy: {test_acc:.4f}")