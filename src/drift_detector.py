import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from scipy.spatial.distance import jensenshannon


def calculate_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> tuple[float, list[dict]]:
    expected = expected.dropna()
    actual = actual.dropna()
    if len(expected) == 0 or len(actual) == 0:
        return 0.0, []

    breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0, []

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_pct = np.clip(expected_counts / len(expected), 1e-6, 1.0)
    actual_pct = np.clip(actual_counts / len(actual), 1e-6, 1.0)

    psi_value = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))
    bin_details = [
        {
            "bin_range": f"{round(float(breakpoints[i]), 2)} to {round(float(breakpoints[i + 1]), 2)}",
            "baseline_pct": round(float(expected_pct[i] * 100), 2),
            "current_pct": round(float(actual_pct[i] * 100), 2),
        }
        for i in range(len(breakpoints) - 1)
    ]
    return round(psi_value, 4), bin_details


def detect_drift(baseline_df: pd.DataFrame, current_df: pd.DataFrame) -> dict:
    drift_report = {}
    shared_cols = [c for c in baseline_df.columns if c in current_df.columns]

    for col in shared_cols:
        base_col = baseline_df[col].dropna()
        curr_col = current_df[col].dropna()

        if pd.api.types.is_numeric_dtype(base_col) and pd.api.types.is_numeric_dtype(curr_col):
            ks_stat, p_value = ks_2samp(base_col, curr_col)
            psi, bins = calculate_psi(base_col, curr_col)
            severity = "HIGH" if psi >= 0.25 else ("MODERATE" if psi >= 0.10 else "LOW")

            drift_report[col] = {
                "type": "numerical",
                "ks_statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_value), 4),
                "psi": psi,
                "drift_detected": bool(p_value < 0.05 or psi >= 0.10),
                "severity": severity,
                "bin_distribution": bins,
            }
        else:
            categories = sorted(list(set(base_col.unique()).union(set(curr_col.unique()))), key=str)
            base_probs = np.array([(base_col == cat).mean() for cat in categories])
            curr_probs = np.array([(curr_col == cat).mean() for cat in categories])
            js_dist = float(jensenshannon(base_probs, curr_probs))

            drift_report[col] = {
                "type": "categorical",
                "js_divergence": round(js_dist, 4),
                "drift_detected": bool(js_dist > 0.15),
                "severity": "HIGH" if js_dist > 0.30 else ("MODERATE" if js_dist > 0.15 else "LOW"),
                "category_shift": {
                    str(cat): {
                        "baseline_pct": round(float(base_probs[i] * 100), 2),
                        "current_pct": round(float(curr_probs[i] * 100), 2),
                    }
                    for i, cat in enumerate(categories)
                },
            }

    return drift_report
