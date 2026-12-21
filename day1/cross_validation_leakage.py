import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset
data = load_breast_cancer()
X, y = data.data, data.target

# 1. Cross-validation (cv=5) with LogisticRegression
# Note: Scaling inside a Pipeline prevents leakage across CV folds
cv_model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=5000, random_state=42)),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(cv_model, X, y, cv=cv, scoring="accuracy")

print(
    f"CV scores: {np.round(scores, 2)} "
    f"mean {scores.mean():.2f} std {scores.std():.2f}"
)

# 2. Data Leakage Demonstration vs Proper Train-Only Scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# LEAKY way: Fit StandardScaler on ALL data (X) before splitting
leaky_scaler = StandardScaler()
X_leaky_scaled = leaky_scaler.fit_transform(X)
X_tr_leaky, X_te_leaky, y_tr_leaky, y_te_leaky = train_test_split(
    X_leaky_scaled, y, test_size=0.2, stratify=y, random_state=42
)
clf_leaky = LogisticRegression(max_iter=5000, random_state=42)
clf_leaky.fit(X_tr_leaky, y_tr_leaky)
leaky_test_acc = clf_leaky.score(X_te_leaky, y_te_leaky)

# PROPER way: Fit StandardScaler ONLY on X_train, transform X_test
proper_scaler = StandardScaler()
X_tr_proper = proper_scaler.fit_transform(X_train)
X_te_proper = proper_scaler.transform(X_test)
clf_proper = LogisticRegression(max_iter=5000, random_state=42)
clf_proper.fit(X_tr_proper, y_train)
proper_test_acc = clf_proper.score(X_te_proper, y_test)

print("\n--- Leakage Comparison ---")
print(f"Leaky test accuracy (scaled full X before split): {leaky_test_acc:.4f}")
print(f"Proper test accuracy (scaler fit on train only): {proper_test_acc:.4f}")