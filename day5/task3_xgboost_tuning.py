from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

RANDOM_STATE = 42
DAY5_DIR = Path("day5")
TRAIN_PATH = DAY5_DIR / "churn_train.csv"
OUTPUT_DIR = DAY5_DIR / "outputs"
REPORT_PATH = DAY5_DIR / "task3_comparison_results.md"


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        tenure = pd.to_numeric(df.get("tenure", 0), errors="coerce").fillna(0)
        monthly = pd.to_numeric(df.get("MonthlyCharges", 0), errors="coerce").fillna(0)
        total = pd.to_numeric(df.get("TotalCharges", np.nan), errors="coerce")
        total_filled = total.fillna(tenure * monthly)

        df["tenure_group"] = pd.cut(
            tenure, bins=[-1, 12, 24, 48, 120], labels=["0-1yr", "1-2yr", "2-4yr", "4yr+"]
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


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Missing {TRAIN_PATH}. Run day5/task1_eda.py first.")

    df = pd.read_csv(TRAIN_PATH)
    target_col = "Churn" if "Churn" in df.columns else "Attrition"
    y = df[target_col].astype(int).values
    X = df.drop(columns=[target_col])

    neg_count = int((y == 0).sum())
    pos_count = int((y == 1).sum())
    spw = neg_count / max(pos_count, 1)
    print(f"Class balance (train): neg={neg_count}, pos={pos_count}, scale_pos_weight={spw:.3f}")
    print(f"XGBoost available: {HAS_XGB}")

    prep = build_preprocessor(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Base 3 models (handling imbalance)
    lr_pipe = Pipeline([
        ("fe", ChurnFeatureEngineer()),
        ("prep", prep),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    rf_pipe = Pipeline([
        ("fe", ChurnFeatureEngineer()),
        ("prep", prep),
        ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    if HAS_XGB:
        xgb_name = "XGBoost (scale_pos_weight)"
        xgb_model = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        xgb_params = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [3, 4, 6],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__subsample": [0.8, 1.0],
        }
    else:
        xgb_name = "HistGradientBoosting (fallback)"
        xgb_model = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=4, class_weight="balanced", random_state=RANDOM_STATE
        )
        xgb_params = {
            "model__max_iter": [100, 200, 300],
            "model__max_depth": [3, 4, 6],
            "model__learning_rate": [0.03, 0.05, 0.1],
        }
    xgb_pipe = Pipeline([("fe", ChurnFeatureEngineer()), ("prep", prep), ("model", xgb_model)])

    # Tune top 2 candidates (Logistic Regression + XGBoost/HistGB) with RandomizedSearchCV
    lr_search = RandomizedSearchCV(
        lr_pipe,
        param_distributions={"model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]},
        n_iter=6,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    lr_search.fit(X, y)

    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        param_distributions=xgb_params,
        n_iter=8,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_search.fit(X, y)

    models = {
        "Logistic Regression (Tuned)": lr_search.best_estimator_,
        "Random Forest (Balanced)": rf_pipe,
        f"{xgb_name} (Tuned)": xgb_search.best_estimator_,
    }

    rows = []
    oof_probs = {}
    plt.figure(figsize=(7, 5))
    for name, pipe in models.items():
        probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        preds = (probs >= 0.5).astype(int)
        auc = roc_auc_score(y, probs)
        f1 = f1_score(y, preds)
        oof_probs[name] = probs
        rows.append((name, auc, f1))
        print(f"{name:38s} | CV ROC-AUC: {auc:.4f} | CV F1 (@0.5): {f1:.4f}")

        fpr, tpr, _ = roc_curve(y, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Day 5 Part 2 — ROC Curves (5-Fold OOF)")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "part2_roc_curves.png", dpi=150)
    plt.close()

    # Best model & business threshold (catch >= 75% of churners)
    best_name, best_auc, _ = max(rows, key=lambda r: r[1])
    best_probs = oof_probs[best_name]
    fpr, tpr, thresholds = roc_curve(y, best_probs)
    idx = np.where(tpr >= 0.75)[0][0]
    chosen_th = float(thresholds[idx])
    th_preds = (best_probs >= chosen_th).astype(int)
    th_rec = recall_score(y, th_preds)
    th_prec = precision_score(y, th_preds)
    th_f1 = f1_score(y, th_preds)

    print(f"\nBest model: {best_name} (ROC-AUC={best_auc:.4f})")
    print(f"Business threshold (target recall >= 0.75): {chosen_th:.3f} | Recall={th_rec:.3f}, Precision={th_prec:.3f}, F1={th_f1:.3f}")

    # Feature importances of best model
    best_pipe = models[best_name]
    best_pipe.fit(X, y)
    feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
    est = best_pipe.named_steps["model"]

    if hasattr(est, "feature_importances_"):
        importances = est.feature_importances_
    elif hasattr(est, "coef_"):
        importances = np.abs(est.coef_[0])
    else:
        importances = np.zeros(len(feat_names))

    imp_df = (
        pd.DataFrame({"feature": feat_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(10)
    )
    plt.figure(figsize=(8, 5))
    imp_df.sort_values("importance").plot(kind="barh", x="feature", y="importance", legend=False)
    plt.title(f"Top 10 Feature Importances — {best_name}")
    plt.xlabel("Importance (abs coef / tree gain)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "part2_feature_importance.png", dpi=150)
    plt.close()

    top5 = imp_df.head(5)["feature"].tolist()
    print("\nTop 5 features:", top5)

    lines = [
        "# Day 5 Part 2 — XGBoost, Tuning & Comparison",
        "",
        f"- **Imbalance handling:** `scale_pos_weight={spw:.3f}` (XGBoost) / `class_weight='balanced'` (LR, RF)",
        f"- **Best model:** **{best_name}** (`ROC-AUC = {best_auc:.4f}`)",
        f"- **Business threshold (catch ≥75% churners):** `{chosen_th:.3f}` → Recall `{th_rec:.3f}`, Precision `{th_prec:.3f}`, F1 `{th_f1:.3f}`",
        "",
        "## Model Comparison (5-Fold Out-of-Fold CV)",
        "| Model | CV ROC-AUC | CV F1 (@0.5) |",
        "|---|---:|---:|",
    ]
    for name, auc, f1 in rows:
        lines.append(f"| {name} | {auc:.4f} | {f1:.4f} |")

    lines += [
        "",
        "## Top 5 Features (Business Interpretation)",
        *[f"{i+1}. `{f}` — strong driver of customer retention/churn risk." for i, f in enumerate(top5)],
        "",
        "## Artifacts",
        "- `day5/outputs/part2_roc_curves.png`",
        "- `day5/outputs/part2_feature_importance.png`",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()