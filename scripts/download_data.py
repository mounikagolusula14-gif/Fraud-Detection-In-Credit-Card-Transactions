"""Download the Kaggle Credit Card Fraud Detection dataset via OpenML (ID 1597).

Saves the dataset to ``data/creditcard.csv`` with the exact Kaggle schema:
``Time, V1..V28, Amount, Class`` (where ``Class`` is integer 0 or 1).
"""

from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / "creditcard.csv"

    if output_path.exists():
        print(f"Dataset already exists at {output_path}")
        return

    print("Fetching Credit Card Fraud dataset (OpenML ID 1597 / Kaggle ULB)...")
    cache_dir = data_dir / ".sklearn_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = fetch_openml(data_id=1597, as_frame=True, parser="auto", data_home=str(cache_dir))
    df: pd.DataFrame = dataset.frame.copy()

    # OpenML stores 'Class' as string/category ('0'/'1'); normalize to int.
    if "Class" in df.columns:
        df["Class"] = df["Class"].astype(str).str.strip("'\"").astype(int)

    expected_cols = (["Time"] if "Time" in df.columns else []) + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Unexpected schema; missing columns: {missing}. Found: {list(df.columns)}")

    df = df[expected_cols]
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} rows and {df.shape[1]} columns to {output_path}")
    print(df["Class"].value_counts().to_dict())


if __name__ == "__main__":
    main()
