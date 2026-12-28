import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

models = {
    'Mean Baseline': DummyRegressor(strategy='mean'),
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(
        n_estimators=150, random_state=42, n_jobs=-1
    ),
}

rows = []
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    predictions[name] = preds

    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    rows.append({
        'Model': name,
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
    })

metrics_df = pd.DataFrame(rows)
print("=== Model | MAE | RMSE | R2 ===")
print(metrics_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

rf_preds = predictions['Random Forest']
lr_preds = predictions['Linear Regression']

axes[0].scatter(y_test, lr_preds, alpha=0.35, s=12, label='Linear Regression')
axes[0].scatter(y_test, rf_preds, alpha=0.35, s=12, label='Random Forest')
min_val = min(y_test.min(), rf_preds.min())
max_val = max(y_test.max(), rf_preds.max())
axes[0].plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5, label='Ideal')
axes[0].set_title('Predicted vs Actual (California Housing)')
axes[0].set_xlabel('Actual Target')
axes[0].set_ylabel('Predicted Target')
axes[0].legend()
axes[0].grid(alpha=0.3)

rf_residuals = y_test - rf_preds
axes[1].scatter(rf_preds, rf_residuals, alpha=0.35, s=12, color='teal')
axes[1].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[1].set_title('Residuals vs Predicted (Random Forest)')
axes[1].set_xlabel('Predicted Target')
axes[1].set_ylabel('Residual (Actual - Predicted)')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('day4/regression_diagnostics.png', dpi=150)
plt.close()
print("\nSaved plot: day4/regression_diagnostics.png")