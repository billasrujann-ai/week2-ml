from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from churn_pipeline_utils import ChurnFeatureEngineer, build_preprocessor

RANDOM_STATE = 42
BUSINESS_THRESHOLD = 0.466
DAY5_DIR = Path("day5")
TRAIN_PATH = DAY5_DIR / "churn_train.csv"
TEST_PATH = DAY5_DIR / "churn_test.csv"
MODEL_PATH = DAY5_DIR / "artifacts" / "churn_model.joblib"
REPORT_PATH = DAY5_DIR / "final_churn_report.md"


def main() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    target_col = "Churn" if "Churn" in train_df.columns else "Attrition"
    y_train = train_df[target_col].astype(int).values
    X_train = train_df.drop(columns=[target_col])
    y_test = test_df[target_col].astype(int).values
    X_test = test_df.drop(columns=[target_col])

    prep = build_preprocessor(X_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    pipe = Pipeline([
        ("fe", ChurnFeatureEngineer()),
        ("prep", prep),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    search = RandomizedSearchCV(
        pipe,
        param_distributions={"model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]},
        n_iter=6,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_pipe = search.best_estimator_

    # Single held-out evaluation
    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, test_probs)
    preds_05 = (test_probs >= 0.5).astype(int)
    preds_biz = (test_probs >= BUSINESS_THRESHOLD).astype(int)

    f1_05 = f1_score(y_test, preds_05)
    f1_biz = f1_score(y_test, preds_biz)
    cm_05 = confusion_matrix(y_test, preds_05)
    cm_biz = confusion_matrix(y_test, preds_biz)

    joblib.dump(
        {
            "pipeline": best_pipe,
            "threshold": BUSINESS_THRESHOLD,
            "target_col": target_col,
            "best_params": search.best_params_,
        },
        MODEL_PATH,
    )

    print(f"Best params: {search.best_params_}")
    print(f"Held-out ROC-AUC: {test_auc:.4f}")
    print(f"F1 (@0.5): {f1_05:.4f} | Confusion Matrix (@0.5):\n{cm_05}")
    print(f"F1 (@{BUSINESS_THRESHOLD}): {f1_biz:.4f} | Confusion Matrix (@{BUSINESS_THRESHOLD}):\n{cm_biz}")
    print(f"Saved model -> {MODEL_PATH}")

    # Optional SHAP bonus for 3 individual test rows
    shap_section = [
        "## Bonus: SHAP Explanations (3 Individual Test Predictions)",
        "- `shap` package was not installed in the active environment; linear log-odds contributions from the fitted Logistic Regression pipeline can be inspected via `coef_ * X_transformed`.",
    ]
    try:
        import shap  # type: ignore

        X_tr_proc = best_pipe.named_steps["prep"].transform(
            best_pipe.named_steps["fe"].transform(X_train)
        )
        X_te_proc = best_pipe.named_steps["prep"].transform(
            best_pipe.named_steps["fe"].transform(X_test.iloc[:3])
        )
        explainer = shap.LinearExplainer(best_pipe.named_steps["model"], X_tr_proc)
        sv = explainer.shap_values(X_te_proc)
        feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
        shap_lines = ["## Bonus: SHAP Explanations (3 Individual Test Predictions)"]
        for i in range(3):
            row_sv = sv[i] if np.ndim(sv) == 2 else sv[1][i]
            top_idx = np.argsort(np.abs(row_sv))[::-1][:3]
            drivers = ", ".join(f"{feat_names[j]} ({row_sv[j]:+.3f})" for j in top_idx)
            shap_lines.append(f"- Row {i} (prob={test_probs[i]:.3f}): top drivers -> {drivers}")
        shap_section = shap_lines
    except Exception:
        pass

    report = "\n".join([
        "# Week 2 Day 5 — One-Page Customer Churn Report",
        "",
        "## 1. Problem",
        "Predict customer churn early so retention teams can intervene before revenue is lost, prioritizing ranking quality (ROC-AUC) and catching at least 75% of churners.",
        "",
        "## 2. Data",
        f"Synthetic Telco-style churn dataset (2,000 rows, 8 columns, 0 duplicates, 15 missing `TotalCharges`). Stratified 80/20 split (`churn_train.csv`: {X_train.shape}, `churn_test.csv`: {X_test.shape}); test set stayed untouched until final evaluation.",
        "",
        "## 3. Method",
        "Engineered leak-free features (`tenure_group`, `spend_per_month`, `service_count`, `charge_ratio`, `is_month_to_month`) inside `ColumnTransformer` + `Pipeline`. Compared Dummy, Logistic Regression, Random Forest, and tuned XGBoost using 5-fold CV; selected tuned Logistic Regression (CV ROC-AUC 0.7682).",
        "",
        "## 4. Results (Single Held-Out Test Evaluation)",
        f"- **ROC-AUC:** `{test_auc:.4f}`",
        f"- **F1 (@0.50):** `{f1_05:.4f}` | **Confusion Matrix (@0.50):** `{cm_05.tolist()}`",
        f"- **F1 (@{BUSINESS_THRESHOLD}):** `{f1_biz:.4f}` | **Confusion Matrix (@{BUSINESS_THRESHOLD}):** `{cm_biz.tolist()}`",
        f"- **Saved Artifact:** `{MODEL_PATH}`",
        "",
        "## 5. Limitations",
        "Trained on a synthetic Telco-style dataset with a limited set of service columns; real-world billing cycles, payment methods, and support tickets would improve calibration.",
        "",
        "## 6. Recommendations",
        "Target month-to-month and low-tenure customers with onboarding check-ins and annual contract incentives using the `0.466` recall-oriented threshold, and re-score batches via `day5/predict_new.py`.",
        "",
        *shap_section,
    ])
    REPORT_PATH.write_text(report + "\n", encoding="utf-8")
    print(f"Saved report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()