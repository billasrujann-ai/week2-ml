import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

rng = np.random.default_rng(42)
n = 200

numeric_cols = ['age', 'income', 'tenure_months', 'visits_per_month']
categorical_cols = ['city', 'plan_tier']

X = pd.DataFrame({
    'age': rng.normal(34, 9, size=n).round(1),
    'income': rng.lognormal(mean=10.8, sigma=0.45, size=n).round(0),
    'tenure_months': rng.integers(1, 60, size=n).astype(float),
    'visits_per_month': rng.gamma(shape=3.0, scale=2.5, size=n).round(1),
    'city': rng.choice(['Hyderabad', 'Chennai', 'Bengaluru', 'Pune'], size=n),
    'plan_tier': rng.choice(['Basic', 'Standard', 'Premium'], size=n),
})

for col in ['age', 'income', 'tenure_months']:
    missing_idx = rng.choice(n, size=12, replace=False)
    X.loc[missing_idx, col] = np.nan

city_miss = rng.choice(n, size=8, replace=False)
plan_miss = rng.choice(n, size=8, replace=False)
X.loc[city_miss, 'city'] = np.nan
X.loc[plan_miss, 'plan_tier'] = np.nan

tier_map = {'Basic': 0.0, 'Standard': 0.6, 'Premium': 1.2}
score = (
    -1.2
    + 0.03 * (X['tenure_months'].fillna(24) - 24)
    + 0.14 * (X['visits_per_month'] - 7)
    + 0.00002 * (X['income'].fillna(50000) - 50000)
    + X['plan_tier'].fillna('Basic').map(tier_map)
    + rng.normal(0, 0.8, size=n)
)
y = (score > 0).astype(int)

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore')),
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_cols),
    ('cat', categorical_transformer, categorical_cols),
])

clf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', LogisticRegression(max_iter=1000, random_state=42)),
])

cv_scores = cross_val_score(clf_pipeline, X, y, cv=5, scoring='accuracy')
print("=== 5-Fold CV (Pipeline + ColumnTransformer + LogisticRegression) ===")
print(f"CV Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
print("Fold scores:", np.round(cv_scores, 4))

clf_pipeline.fit(X, y)

new_rows = pd.DataFrame({
    'age': [24.0, np.nan, 52.0],
    'income': [28000.0, 120000.0, np.nan],
    'tenure_months': [3.0, 48.0, 18.0],
    'visits_per_month': [1.5, 16.0, 6.0],
    'city': ['Hyderabad', 'Delhi', np.nan],
    'plan_tier': ['Basic', 'Premium', 'Standard'],
})

preds = clf_pipeline.predict(new_rows)
print("\n=== Predictions for 3 New Raw Rows (No Manual Preprocessing) ===")
print(preds)

model_path = 'day3/churn_pipeline.joblib'
joblib.dump(clf_pipeline, model_path)
loaded_pipeline = joblib.load(model_path)
loaded_preds = loaded_pipeline.predict(new_rows)
print("Reloaded joblib predictions match:", np.array_equal(preds, loaded_preds))

poly_numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler()),
])

poly_preprocessor = ColumnTransformer(transformers=[
    ('num', poly_numeric_transformer, numeric_cols),
    ('cat', categorical_transformer, categorical_cols),
])

poly_pipeline = Pipeline(steps=[
    ('preprocessor', poly_preprocessor),
    ('model', LogisticRegression(max_iter=1000, random_state=42)),
])

poly_cv_scores = cross_val_score(poly_pipeline, X, y, cv=5, scoring='accuracy')
print("\n=== Bonus: PolynomialFeatures (degree=2) in Numeric Branch ===")
print(f"Base CV Accuracy : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
print(f"Poly CV Accuracy : {poly_cv_scores.mean():.4f} +/- {poly_cv_scores.std():.4f}")
