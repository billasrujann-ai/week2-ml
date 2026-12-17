import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 1. Load dataset and print shape & class balance
data = load_breast_cancer()
X, y = data.data, data.target

print(f"Dataset shape: {X.shape}")
print("Class balance:")
unique, counts = pd.Series(y).value_counts().sort_index().index, pd.Series(y).value_counts().sort_index().values
for cls, cnt in zip(unique, counts):
    print(f"  Class {cls} ({data.target_names[cls]}): {cnt} ({cnt / len(y) * 100:.2f}%)")

# 2. Split into 60% train / 20% validation / 20% test using train_test_split twice
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
# 0.25 of remaining 80% = 20% of total dataset
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(f"\nSplit sizes -> Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")

# 3. Train DecisionTreeClassifier for different max_depth values
depths = [1, 3, 5, 10, None]
results = []

for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, clf.predict(X_train))
    val_acc = accuracy_score(y_val, clf.predict(X_val))

    results.append({
        "Depth": "None" if d is None else str(d),
        "Train Accuracy": round(train_acc, 4),
        "Validation Accuracy": round(val_acc, 4),
    })

results_df = pd.DataFrame(results)
print("\nResults Table:")
print(results_df.to_string(index=False))

# 4. Plot depth vs accuracy and mark where overfitting begins
x_labels = results_df["Depth"].tolist()
x_pos = range(len(x_labels))

plt.figure(figsize=(8, 5))
plt.plot(x_pos, results_df["Train Accuracy"], marker="o", linewidth=2, label="Train Accuracy")
plt.plot(x_pos, results_df["Validation Accuracy"], marker="s", linewidth=2, label="Validation Accuracy")

# Find the depth with best validation accuracy; overfitting begins after that point
best_idx = results_df["Validation Accuracy"].idxmax()
overfit_start_idx = best_idx + 1 if best_idx + 1 < len(x_labels) else best_idx

plt.axvline(
    x=overfit_start_idx,
    color="red",
    linestyle="--",
    label=f"Overfitting begins (after depth={x_labels[best_idx]})",
)

plt.xticks(x_pos, x_labels)
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Depth vs Accuracy (Breast Cancer Dataset)")
plt.ylim(0.85, 1.02)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig("depth_vs_accuracy.png", dpi=150)
print("\nPlot saved as depth_vs_accuracy.png")
plt.show()