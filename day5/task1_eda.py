from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
DAY5_DIR = Path("day5")
OUTPUT_DIR = DAY5_DIR / "outputs"
REPORT_PATH = DAY5_DIR / "task1_eda_notes.md"

DATA_CANDIDATES = [
    DAY5_DIR / "telco_churn.csv",
    DAY5_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    DAY5_DIR / "hr_attrition.csv",
    Path("data/telco_churn.csv"),
    Path("data/hr_attrition.csv"),
]


def load_or_create_data() -> tuple[pd.DataFrame, str]:
    for p in DATA_CANDIDATES:
        if p.exists():
            return pd.read_csv(p), str(p)

    # Fallback: synthetic Telco-like churn dataset (so script runs immediately)
    rng = np.random.default_rng(RANDOM_STATE)
    n = 2000
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20])
    tenure = rng.integers(1, 72, size=n)
    monthly = np.round(rng.uniform(20, 115, size=n), 2)
    tech_support = rng.choice(["Yes", "No"], size=n, p=[0.35, 0.65])
    internet = rng.choice(["Fiber optic", "DSL", "No"], size=n, p=[0.45, 0.35, 0.20])
    total = np.round(tenure * monthly + rng.normal(0, 50, size=n), 2)
    total = np.where(total < 0, monthly, total)

    logit = (
        -1.0
        + 1.3 * (contract == "Month-to-month")
        - 0.6 * (contract == "Two year")
        - 0.03 * tenure
        + 0.015 * monthly
        + 0.5 * (tech_support == "No")
        + 0.4 * (internet == "Fiber optic")
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = np.where(rng.random(n) < prob, "Yes", "No")

    df = pd.DataFrame({
        "customerID": [f"CUST-{i:04d}" for i in range(n)],
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Contract": contract,
        "TechSupport": tech_support,
        "InternetService": internet,
        "Churn": churn,
    })
    # Introduce a few realistic missing values in TotalCharges
    miss_idx = rng.choice(n, size=15, replace=False)
    df.loc[miss_idx, "TotalCharges"] = np.nan
    return df, "synthetic_telco_churn (generated in-memory)"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, source = load_or_create_data()

    print(f"Source: {source}")
    print(f"Shape: {df.shape}")
    print("\nData types:\n", df.dtypes)
    print("\nMissing values (>0):\n", df.isna().sum()[lambda s: s > 0])
    print(f"\nDuplicates: {df.duplicated().sum()}")

    df_clean = df.copy()
    for id_col in ["customerID", "EmployeeNumber"]:
        if id_col in df_clean.columns:
            df_clean = df_clean.drop(columns=[id_col])

    target_col = "Churn" if "Churn" in df_clean.columns else "Attrition"
    if "TotalCharges" in df_clean.columns:
        df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")

    y = df_clean[target_col].astype(str).str.strip().map({"Yes": 1, "No": 0, "1": 1, "0": 0}).astype(int)
    X = df_clean.drop(columns=[target_col])

    counts = y.value_counts().to_dict()
    pos_rate = y.mean()
    print(f"\nTarget ({target_col}) balance: {counts} | Positive rate: {pos_rate:.4f}")

    # Immediately hold out 20% test set (do NOT touch until final step)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    train_df = X_train.copy()
    train_df[target_col] = y_train
    test_df = X_test.copy()
    test_df[target_col] = y_test
    train_df.to_csv(DAY5_DIR / "churn_train.csv", index=False)
    test_df.to_csv(DAY5_DIR / "churn_test.csv", index=False)
    print(f"Saved split -> train: {train_df.shape}, test: {test_df.shape}")

    eda = X_train.copy()
    eda["target"] = y_train

    # Chart 1: Target class balance
    plt.figure(figsize=(6, 4))
    eda["target"].value_counts().sort_index().plot(kind="bar")
    plt.xticks([0, 1], ["No (0)", "Yes (1)"], rotation=0)
    plt.ylabel("Count")
    plt.title(f"1. {target_col} Class Balance (Train)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_1_target_balance.png", dpi=150)
    plt.close()

    # Chart 2: Tenure / Numeric vs Target
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    c2 = "tenure" if "tenure" in num_cols else ("MonthlyIncome" if "MonthlyIncome" in num_cols else num_cols[0])
    plt.figure(figsize=(6, 4))
    eda.boxplot(column=c2, by="target")
    plt.suptitle("")
    plt.title(f"2. {c2} vs {target_col}")
    plt.xlabel(target_col)
    plt.ylabel(c2)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_2_numeric_vs_target.png", dpi=150)
    plt.close()

    # Chart 3: Churn rate by Contract / Department
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    c3 = "Contract" if "Contract" in cat_cols else ("Department" if "Department" in cat_cols else cat_cols[0])
    plt.figure(figsize=(7, 4))
    eda.groupby(c3)["target"].mean().sort_values(ascending=False).plot(kind="bar")
    plt.ylabel("Churn / Attrition Rate")
    plt.title(f"3. {target_col} Rate by {c3}")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_3_cat_rate.png", dpi=150)
    plt.close()

    # Chart 4: Missingness in raw data
    plt.figure(figsize=(7, 4))
    df.isna().sum().sort_values(ascending=False).head(10).plot(kind="bar")
    plt.ylabel("Missing Count")
    plt.title("4. Missing Values per Column (Raw Data)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_4_missingness.png", dpi=150)
    plt.close()

    # Chart 5: Numeric correlation with target
    plt.figure(figsize=(7, 4))
    eda[num_cols + ["target"]].corr()["target"].drop("target").sort_values().plot(kind="barh")
    plt.xlabel(f"Correlation with {target_col}")
    plt.title(f"5. Numeric Correlation with {target_col}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_5_correlation.png", dpi=150)
    plt.close()

    notes = "\n".join([
        "# Day 5 Task 1 — Data & EDA Notes",
        "",
        f"- **Dataset:** `{source}` | Shape: `{df.shape}` | Duplicates: `{df.duplicated().sum()}`",
        f"- **Target ({target_col}):** `{counts}` (positive rate: `{pos_rate:.4f}`)",
        f"- **Held-out split:** `day5/churn_train.csv` {train_df.shape}, `day5/churn_test.csv` {test_df.shape} (untouched until final step)",
        "",
        "## Assumptions & Metric Selection",
        "- **Primary metric:** **ROC-AUC** (handles class imbalance and evaluates ranking across all thresholds).",
        "- **Secondary metric:** **F1-score** (balances precision and recall once a business threshold is selected).",
        "- **Assumptions:** ID columns carry no predictive signal; missing values will be imputed inside a leak-free Pipeline.",
    ])
    REPORT_PATH.write_text(notes, encoding="utf-8")
    print(f"\nDone! Saved 5 charts to {OUTPUT_DIR} and notes to {REPORT_PATH}")


if __name__ == "__main__":
    main()