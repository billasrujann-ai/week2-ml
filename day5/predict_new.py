import argparse
from pathlib import Path
import joblib
import pandas as pd

DEFAULT_MODEL = Path("day5/artifacts/churn_model.joblib")
DEFAULT_OUT = Path("day5/predictions.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score new customer CSV with saved churn model.")
    parser.add_argument("--input", required=True, help="Path to new customers CSV")
    parser.add_argument("--output", default=str(DEFAULT_OUT), help="Output CSV path")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Saved joblib bundle path")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    pipe = bundle["pipeline"]
    threshold = float(bundle.get("threshold", 0.5))

    df = pd.read_csv(args.input)
    X_new = df.drop(columns=[c for c in ["Churn", "Attrition"] if c in df.columns], errors="ignore")
    probs = pipe.predict_proba(X_new)[:, 1]

    out = df.copy()
    out["churn_probability"] = probs
    out["churn_prediction"] = (probs >= threshold).astype(int)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out)} predictions -> {out_path} (threshold={threshold:.3f})")


if __name__ == "__main__":
    main()