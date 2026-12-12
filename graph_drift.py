import numpy as np
import pandas as pd


def detect_correlation_fractures(base_df: pd.DataFrame, curr_df: pd.DataFrame, threshold: float = 0.20) -> dict:
    """Detects broken inter-column relationships via correlation matrix Frobenius norm & edge deltas."""
    shared_num = [
        c for c in base_df.select_dtypes(include=[np.number]).columns
        if c in curr_df.select_dtypes(include=[np.number]).columns
    ]
    if len(shared_num) < 2:
        return {"frobenius_fracture": 0.0, "fractured_pairs": []}

    base_corr = base_df[shared_num].corr().fillna(0.0)
    curr_corr = curr_df[shared_num].corr().fillna(0.0)
    diff_matrix = (curr_corr - base_corr).abs()

    frobenius_score = float(np.linalg.norm(diff_matrix.values, ord="fro"))
    fractured_pairs = []

    for i in range(len(shared_num)):
        for j in range(i + 1, len(shared_num)):
            c1, c2 = shared_num[i], shared_num[j]
            b_val = float(base_corr.loc[c1, c2])
            c_val = float(curr_corr.loc[c1, c2])
            delta = abs(c_val - b_val)
            if delta >= threshold:
                fractured_pairs.append({
                    "feature_pair": f"{c1} <-> {c2}",
                    "baseline_corr": round(b_val, 3),
                    "current_corr": round(c_val, 3),
                    "structural_shift": round(delta, 3),
                })

    fractured_pairs.sort(key=lambda x: x["structural_shift"], reverse=True)
    return {
        "frobenius_fracture": round(frobenius_score, 4),
        "fractured_pairs": fractured_pairs,
    }
