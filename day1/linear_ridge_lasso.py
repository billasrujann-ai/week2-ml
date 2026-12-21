import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Load diabetes dataset and split 80/20
data = load_diabetes()
X, y = data.data, data.target
feature_names = data.feature_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
lin_pred = lin_reg.predict(X_test)
lin_rmse = root_mean_squared_error(y_test, lin_pred)

coef_df = pd.DataFrame({
    "feature": feature_names,
    "linear_coef": lin_reg.coef_,
    "abs_coef": np.abs(lin_reg.coef_),
}).sort_values("abs_coef", ascending=False)

print("Top 5 largest LinearRegression coefficients (by magnitude):")
print(coef_df[["feature", "linear_coef"]].head(5).to_string(index=False))

# 3. Ridge (alpha=1.0) and Lasso (alpha=0.1)
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
ridge_pred = ridge.predict(X_test)
ridge_rmse = root_mean_squared_error(y_test, ridge_pred)

lasso = Lasso(alpha=0.1, max_iter=10000)
lasso.fit(X_train, y_train)
lasso_pred = lasso.predict(X_test)
lasso_rmse = root_mean_squared_error(y_test, lasso_pred)

# Compare coefficients
compare_df = pd.DataFrame({
    "feature": feature_names,
    "Linear": lin_reg.coef_,
    "Ridge(1.0)": ridge.coef_,
    "Lasso(0.1)": lasso.coef_,
})
print("\nCoefficient Comparison:")
print(compare_df.to_string(index=False))

# 4. Count exact zero coefficients in Lasso
lasso_zeros = int(np.sum(lasso.coef_ == 0))
ridge_zeros = int(np.sum(ridge.coef_ == 0))
lin_zeros = int(np.sum(lin_reg.coef_ == 0))

print(f"\nExact zero coefficients -> Linear: {lin_zeros}, Ridge: {ridge_zeros}, Lasso: {lasso_zeros}")

# 5. Submission Table
summary_df = pd.DataFrame([
    {"Model": "LinearRegression", "Test RMSE": round(lin_rmse, 4), "Number of zero coefficients": lin_zeros},
    {"Model": "Ridge (alpha=1.0)", "Test RMSE": round(ridge_rmse, 4), "Number of zero coefficients": ridge_zeros},
    {"Model": "Lasso (alpha=0.1)", "Test RMSE": round(lasso_rmse, 4), "Number of zero coefficients": lasso_zeros},
])
print("\nSubmission Table:")
print(summary_df.to_string(index=False))