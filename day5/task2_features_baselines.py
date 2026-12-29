from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DAY5_DIR = Path("day5")
TRAIN_PATH = DAY5_DIR / "churn_train.csv"
RESULTS_PATH = DAY5_DIR / "task2_baseline_results.md"


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates leak-free domain features from churn train rows."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()

        tenure = pd.to_numeric(df.get("tenure", 0), errors="coerce").fillna(0)
        monthly = pd.to_numeric(df.get("MonthlyCharges", 0), errors="coerce").fillna(0)
        total = pd.to_numeric(df.get("TotalCharges", np.nan), errors="coerce")
        total_filled = total.fillna(tenure * monthly)

        # 1. Tenure groups
        df["tenure_group"] = pd.cut(
            tenure,
            bins=[-1, 12, 24, 48, 120],
            labels=["0-1yr", "1-2yr", "2-4yr", "4yr+"],
        ).astype(str)

        # 2. Spend per month (safe division)
        df["spend_per_month"] = total_filled / (tenure + 1.0)

        # 3. Count of active services
        service_cols = [c for c in ["TechSupport", "InternetService"] if c in df.columns]
        service_count = pd.Series(0, index=df.index, dtype=int)
        for col in service_cols:
            vals = df[col].astype(str).str.strip().str.lower()
            service_count += (~vals.isin(["no", "none", "nan", ""])).astype(int)
        df["service_count"] = service_count

        # 4. Charge ratio (current monthly rate vs historical spend per month)
        df["charge_ratio"] = monthly / (df["spend_per_month"] + 1.0)

        # 5. Month-to-month contract flag
        if "Contract" in df.columns:
            df["is_month_to_month"] = (
                df["Contract"].astype(str).str.strip().str.lower() == "month-to-month"
            ).astype(int)
        else:
            df["is_month_to_month"] = 0

        return df


def build_preprocessor(X_sample: pd.DataFrame) -> ColumnTransformer:
    engineered = ChurnFeatureEngineer().transform(X_sample)
    num_cols = engineered.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = engineered.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def main() -> None:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Missing {TRAIN_PATH}. Run day5/task1_eda.py first.")

    train_df = pd.read_csv(TRAIN_PATH)
    target_col = "Churn" if "Churn" in train_df.columns else "Attrition"
    y = train_df[target_col].astype(int)
    X = train_df.drop(columns=[target_col])

    preprocessor = build_preprocessor(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    models = {
        "Dummy Classifier (stratified)": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    rows = []
    for name, clf in models.items():
        pipe = Pipeline([
            ("features", ChurnFeatureEngineer()),
            ("prep", preprocessor),
            ("model", clf),
        ])
        scores = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "f1": "f1"},
            n_jobs=-1,
        )
        auc_mean = scores["test_roc_auc"].mean()
        f1_mean = scores["test_f1"].mean()
        rows.append((name, auc_mean, f1_mean))
        print(f"{name:30s} | CV ROC-AUC: {auc_mean:.4f} | CV F1: {f1_mean:.4f}")

    table_lines = [
        "# Day 5 Task 2 — Baseline Results (5-Fold Stratified CV)",
        "",
        "Engineered features: `tenure_group`, `spend_per_month`, `service_count`, `charge_ratio`, `is_month_to_month`.",
        "Held-out `day5/churn_test.csv` was NOT touched.",
        "",
        "| Model | CV ROC-AUC | CV F1 |",
        "|---|---:|---:|",
    ]
    for name, auc_mean, f1_mean in rows:
        table_lines.append(f"| {name} | {auc_mean:.4f} | {f1_mean:.4f} |")

    RESULTS_PATH.write_text("\n".join(table_lines) + "\n", encoding="utf-8")
    print(f"\nSaved results table -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()