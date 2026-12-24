import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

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

dummy = DummyClassifier(strategy='most_frequent')
dummy.fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)

print("=== Dummy Majority-Class Model ===")
print(f"Accuracy : {accuracy_score(y_test, dummy_pred):.4f}")
print(f"Precision: {precision_score(y_test, dummy_pred, zero_division=0):.4f}")
print(f"Recall   : {recall_score(y_test, dummy_pred, zero_division=0):.4f}")
print(f"F1 Score : {f1_score(y_test, dummy_pred, zero_division=0):.4f}")

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_cm = confusion_matrix(y_test, lr_pred)

print("\n=== LogisticRegression (Default) ===")
print("Confusion Matrix:\n", lr_cm)
print(classification_report(y_test, lr_pred, digits=4, zero_division=0))

lr_bal = LogisticRegression(
    class_weight='balanced', max_iter=1000, random_state=42
)
lr_bal.fit(X_train, y_train)
bal_pred = lr_bal.predict(X_test)
bal_cm = confusion_matrix(y_test, bal_pred)

print("=== LogisticRegression (class_weight='balanced') ===")
print("Confusion Matrix:\n", bal_cm)
print(classification_report(y_test, bal_pred, digits=4, zero_division=0))

print("=== Side-by-Side Comparison (Positive / Fraud Class = 1) ===")
print(
    f"Default  -> Recall: {recall_score(y_test, lr_pred):.4f} | "
    f"F1: {f1_score(y_test, lr_pred):.4f}"
)
print(
    f"Balanced -> Recall: {recall_score(y_test, bal_pred):.4f} | "
    f"F1: {f1_score(y_test, bal_pred):.4f}"
)