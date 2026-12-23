import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.DataFrame({
    'age': [25, None, 40, 35, None],
    'income': [30000, 45000, None, 80000, 52000],
})
imputer = SimpleImputer(strategy='median')
num_df = pd.DataFrame(
    imputer.fit_transform(df),
    columns=['age', 'income'],
)

std_scaler = StandardScaler()
std_scaled = std_scaler.fit_transform(num_df)
std_df = pd.DataFrame(std_scaled, columns=['age', 'income'])

print("=== StandardScaler (age, income) ===")
print(std_df)
print("Mean (~0):", std_df.mean().round(6).to_dict())
print("Std  (~1):", std_df.std(ddof=0).round(6).to_dict())

minmax_scaler = MinMaxScaler()
minmax_scaled = minmax_scaler.fit_transform(num_df)
minmax_df = pd.DataFrame(minmax_scaled, columns=['age', 'income'])

print("\n=== MinMaxScaler (age, income) ===")
print(minmax_df)
print("Min (0):", minmax_df.min().to_dict())
print("Max (1):", minmax_df.max().to_dict())

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
)

knn_raw = KNeighborsClassifier(n_neighbors=5)
knn_raw.fit(X_train, y_train)
knn_raw_acc = accuracy_score(y_test, knn_raw.predict(X_test))

scaler_bc = StandardScaler()
X_train_scaled = scaler_bc.fit_transform(X_train)
X_test_scaled = scaler_bc.transform(X_test)

knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_train_scaled, y_train)
knn_scaled_acc = accuracy_score(y_test, knn_scaled.predict(X_test_scaled))

dt_raw = DecisionTreeClassifier(random_state=42)
dt_raw.fit(X_train, y_train)
dt_raw_acc = accuracy_score(y_test, dt_raw.predict(X_test))

dt_scaled = DecisionTreeClassifier(random_state=42)
dt_scaled.fit(X_train_scaled, y_train)
dt_scaled_acc = accuracy_score(y_test, dt_scaled.predict(X_test_scaled))

print("\n=== Breast Cancer Model Comparison ===")
print(f"KNN without scaling : {knn_raw_acc:.4f}")
print(f"KNN with scaling    : {knn_scaled_acc:.4f}")
print(f"DT without scaling  : {dt_raw_acc:.4f}")
print(f"DT with scaling     : {dt_scaled_acc:.4f}")

outlier_df = pd.DataFrame({
    'income': [30000, 45000, 52000, 80000, 1000000],
})

std_out = StandardScaler().fit_transform(outlier_df).ravel()
minmax_out = MinMaxScaler().fit_transform(outlier_df).ravel()
robust_out = RobustScaler().fit_transform(outlier_df).ravel()

print("\n=== Bonus: Outlier Scaling Comparison (income with 1,000,000 spike) ===")
comparison_out = pd.DataFrame({
    'raw': outlier_df['income'],
    'standard': np.round(std_out, 3),
    'minmax': np.round(minmax_out, 3),
    'robust': np.round(robust_out, 3),
})
print(comparison_out)