from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

OUT_DIR = Path(__file__).resolve().parent

# 1. Load Wine dataset and split 80/20
wine = load_wine()
X, y = wine.data, wine.target
feature_names = wine.feature_names
class_names = list(wine.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Compare criterion='gini' vs 'entropy'
print("=== Gini vs Entropy Comparison ===")
results = []
for crit in ["gini", "entropy"]:
    clf = DecisionTreeClassifier(criterion=crit, random_state=42)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    results.append({"Criterion": crit, "Test Accuracy": round(acc, 4)})

print(pd.DataFrame(results).to_string(index=False))

# 3. Tune max_depth and min_samples_leaf
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 5, 6, None],
    "min_samples_leaf": [1, 2, 4, 6],
}
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="accuracy",
)
grid.fit(X_train, y_train)

best_dt = grid.best_estimator_
best_test_acc = accuracy_score(y_test, best_dt.predict(X_test))

print("\n=== Hyperparameter Tuning (5-fold CV) ===")
print(f"Best Params: {grid.best_params_}")
print(f"Best CV Accuracy: {grid.best_score_:.4f}")
print(f"Best Model Test Accuracy: {best_test_acc:.4f}")

# 4. Plot tree with max_depth=3
tree_d3 = DecisionTreeClassifier(
    criterion=grid.best_params_["criterion"],
    max_depth=3,
    min_samples_leaf=grid.best_params_["min_samples_leaf"],
    random_state=42,
)
tree_d3.fit(X_train, y_train)

fig, ax = plt.subplots(figsize=(16, 8))
plot_tree(
    tree_d3,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True,
    fontsize=9,
    ax=ax,
)
ax.set_title("Wine Decision Tree (max_depth=3)")
tree_path = OUT_DIR / "wine_decision_tree.png"
fig.tight_layout()
fig.savefig(tree_path, dpi=150)
print(f"\nSaved tree image: {tree_path}")

# 5. Top 5 Feature Importances (from best tuned tree)
imp_df = (
    pd.DataFrame({"Feature": feature_names, "Importance": best_dt.feature_importances_})
    .sort_values("Importance", ascending=False)
    .reset_index(drop=True)
)
print("\n=== Top 5 Most Important Features ===")
print(imp_df.head(5).to_string(index=False))