import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Binary Logistic Regression on Breast Cancer
bc = load_breast_cancer()
X_bc, y_bc = bc.data, bc.target

X_train, X_test, y_train, y_test = train_test_split(
    X_bc, y_bc, test_size=0.2, stratify=y_bc, random_state=42
)

bc_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000, random_state=42),
)
bc_model.fit(X_train, y_train)

y_pred_default = bc_model.predict(X_test)
y_proba = bc_model.predict_proba(X_test)
pos_proba = y_proba[:, 1]

print(f"Breast Cancer Accuracy (threshold=0.5): {accuracy_score(y_test, y_pred_default):.4f}")

# First 5 test rows: predict_proba vs predict
first_5_df = pd.DataFrame({
    "row": range(5),
    "p_class_0": np.round(y_proba[:5, 0], 4),
    "p_class_1": np.round(pos_proba[:5], 4),
    "predict_default": y_pred_default[:5],
    "y_true": y_test[:5],
})
print("\nFirst 5 test rows (predict_proba vs predict):")
print(first_5_df.to_string(index=False))

# 2. Decision threshold 0.5 vs 0.3
pred_03 = (pos_proba >= 0.3).astype(int)
changed_count = int(np.sum(y_pred_default != pred_03))

print(f"\nPositive predictions @ 0.5: {int(np.sum(y_pred_default))}")
print(f"Positive predictions @ 0.3: {int(np.sum(pred_03))}")
print(f"Rows where prediction changed: {changed_count}")

diff_df = pd.DataFrame({
    "test_idx": np.where(y_pred_default != pred_03)[0],
    "p_class_1": np.round(pos_proba[y_pred_default != pred_03], 4),
    "pred_0.5": y_pred_default[y_pred_default != pred_03],
    "pred_0.3": pred_03[y_pred_default != pred_03],
    "y_true": y_test[y_pred_default != pred_03],
})
if not diff_df.empty:
    print("\nChanged rows:")
    print(diff_df.to_string(index=False))

# 3. Multi-class Logistic Regression on Iris
iris = load_iris()
X_ir, y_ir = iris.data, iris.target
X_ir_tr, X_ir_te, y_ir_tr, y_ir_te = train_test_split(
    X_ir, y_ir, test_size=0.2, stratify=y_ir, random_state=42
)

iris_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000, random_state=42),
)
iris_model.fit(X_ir_tr, y_ir_tr)
iris_proba = iris_model.predict_proba(X_ir_te[:3])
iris_pred = iris_model.predict(X_ir_te[:3])

iris_table = pd.DataFrame(
    np.round(iris_proba, 4),
    columns=[f"P({name})" for name in iris.target_names],
)
iris_table["predicted_class"] = [iris.target_names[i] for i in iris_pred]
iris_table["actual_class"] = [iris.target_names[i] for i in y_ir_te[:3]]
print("\nIris Probability Table (3 flowers):")
print(iris_table.to_string(index=False))

# 4. Bonus Challenge: Thresholds 0.1 to 0.9 plot
thresholds = np.round(np.linspace(0.1, 0.9, 9), 2)
pos_counts = [int(np.sum(pos_proba >= t)) for t in thresholds]

plt.figure(figsize=(7, 4.5))
plt.plot(thresholds, pos_counts, marker="o")
plt.axvline(0.5, linestyle="--", color="gray", label="Default (0.5)")
plt.axvline(0.3, linestyle=":", color="orange", label="Lowered (0.3)")
plt.title("Positive Predictions vs Decision Threshold (Breast Cancer)")
plt.xlabel("Decision Threshold")
plt.ylabel("Number of Positive Predictions")
plt.xticks(thresholds)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("threshold_vs_positives.png", dpi=150)
print("\nSaved plot: threshold_vs_positives.png")