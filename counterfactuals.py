import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def explain_counterfactuals(
    df: pd.DataFrame,
    flagged_records: list[dict],
    contamination: float = 0.03,
    max_rows: int = 10,
) -> list[dict]:
    """Finds the minimal single-feature edit needed to flip an Isolation Forest anomaly to normal."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2 or not flagged_records:
        return []

    clean_df = df[num_cols].dropna()
    if len(clean_df) < 20:
        return []

    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(clean_df)
    medians = clean_df.median()

    results = []
    for rec in flagged_records[:max_rows]:
        idx = rec.get("row_index", rec.get("index"))
        if idx is None or idx not in clean_df.index:
            continue

        orig_row = clean_df.loc[idx].copy()
        if model.predict(orig_row.to_frame().T)[0] == 1:
            continue

        best_change = None
        best_rel_shift = float("inf")

        for col in num_cols:
            orig_val = float(orig_row[col])
            med_val = float(medians[col])
            span = abs(orig_val - med_val)
            if span == 0:
                continue

            # Binary-like interpolation between original value and column median
            for alpha in np.linspace(0.1, 1.0, 19):
                candidate = orig_row.copy()
                new_val = orig_val + alpha * (med_val - orig_val)
                candidate[col] = new_val
                if model.predict(candidate.to_frame().T)[0] == 1:
                    rel_shift = alpha
                    if rel_shift < best_rel_shift:
                        best_rel_shift = rel_shift
                        best_change = {
                            "row_index": int(idx),
                            "feature_to_adjust": col,
                            "current_value": round(orig_val, 2),
                            "counterfactual_target": round(new_val, 2),
                            "delta": round(new_val - orig_val, 2),
                            "minimal_intervention": f"Adjust `{col}`: {orig_val:.2f} -> {new_val:.2f}",
                        }
                    break

        if best_change:
            results.append(best_change)

    return results
