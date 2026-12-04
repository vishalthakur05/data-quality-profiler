import numpy as np
import pandas as pd
from pathlib import Path


def generate():
    Path("data").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n = 1000

    baseline = pd.DataFrame({
        "age": rng.normal(35, 8, n).round(1),
        "income": rng.normal(60000, 12000, n).round(2),
        "credit_score": rng.normal(700, 45, n).round(0),
        "region": rng.choice(["North", "South", "East", "West"], n, p=[0.4, 0.3, 0.2, 0.1]),
    })
    baseline.to_csv("data/baseline.csv", index=False)

    current = pd.DataFrame({
        "age": rng.normal(46, 10, n).round(1),
        "income": rng.normal(82000, 18000, n).round(2),
        "credit_score": rng.normal(695, 45, n).round(0),
        "region": rng.choice(["North", "South", "East", "West"], n, p=[0.1, 0.2, 0.5, 0.2]),
    })

    null_idx = rng.choice(n, size=120, replace=False)
    current.loc[null_idx, "credit_score"] = np.nan

    current.loc[:14, "income"] = 450000.00
    current.loc[:14, "age"] = 19.0
    current.to_csv("data/current.csv", index=False)
    print("[OK] Generated data/baseline.csv and data/current.csv")


if __name__ == "__main__":
    generate()
