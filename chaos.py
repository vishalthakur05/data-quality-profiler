import numpy as np
import pandas as pd


def inject_chaos(
    df: pd.DataFrame,
    null_rate: float = 0.0,
    drift_sigma: float = 0.0,
    outlier_rate: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Returns a corrupted copy of df with synthetic nulls, mean drift, and extreme outliers."""
    rng = np.random.default_rng(seed)
    corrupted = df.copy()
    numeric_cols = corrupted.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_cols:
        return corrupted

    target_col = numeric_cols[0]

    if null_rate > 0:
        mask = rng.random(len(corrupted)) < null_rate
        corrupted.loc[mask, target_col] = np.nan

    if drift_sigma != 0:
        std = corrupted[target_col].std()
        if pd.notna(std) and std > 0:
            corrupted[target_col] = corrupted[target_col] + (drift_sigma * std)

    if outlier_rate > 0:
        n_outliers = max(1, int(len(corrupted) * outlier_rate))
        outlier_idx = rng.choice(corrupted.index, size=n_outliers, replace=False)
        for col in numeric_cols[:2]:
            col_mean = corrupted[col].mean()
            col_std = corrupted[col].std() or 1.0
            corrupted.loc[outlier_idx, col] = col_mean + (6.0 * col_std)

    return corrupted
