import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates leak-free domain features from churn rows."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        tenure = pd.to_numeric(df.get("tenure", 0), errors="coerce").fillna(0)
        monthly = pd.to_numeric(df.get("MonthlyCharges", 0), errors="coerce").fillna(0)
        total = pd.to_numeric(df.get("TotalCharges", np.nan), errors="coerce")
        total_filled = total.fillna(tenure * monthly)

        df["tenure_group"] = pd.cut(
            tenure,
            bins=[-1, 12, 24, 48, 120],
            labels=["0-1yr", "1-2yr", "2-4yr", "4yr+"],
        ).astype(str)
        df["spend_per_month"] = total_filled / (tenure + 1.0)

        service_cols = [c for c in ["TechSupport", "InternetService"] if c in df.columns]
        service_count = pd.Series(0, index=df.index, dtype=int)
        for col in service_cols:
            vals = df[col].astype(str).str.strip().str.lower()
            service_count += (~vals.isin(["no", "none", "nan", ""])).astype(int)
        df["service_count"] = service_count
        df["charge_ratio"] = monthly / (df["spend_per_month"] + 1.0)

        if "Contract" in df.columns:
            df["is_month_to_month"] = (
                df["Contract"].astype(str).str.strip().str.lower() == "month-to-month"
            ).astype(int)
        else:
            df["is_month_to_month"] = 0
        return df


def build_preprocessor(X_sample: pd.DataFrame) -> ColumnTransformer:
    eng = ChurnFeatureEngineer().transform(X_sample)
    num_cols = eng.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = eng.select_dtypes(exclude=[np.number]).columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])