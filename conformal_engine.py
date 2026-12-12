import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def run_conformal_calibration(
    base_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    alpha: float = 0.05,
) -> tuple[dict, pd.DataFrame]:
    """Calibrates Isolation Forest non-conformity scores with finite-sample conformal p-values."""
    num_cols = [
        c for c in base_df.select_dtypes(include=[np.number]).columns
        if c in curr_df.select_dtypes(include=[np.number]).columns
    ]
    if len(num_cols) < 1:
        return {}, pd.DataFrame()

    b_clean = base_df[num_cols].dropna()
    c_clean = curr_df[num_cols].dropna()
    if len(b_clean) < 30 or len(c_clean) < 5:
        return {}, pd.DataFrame()

    # Split baseline into proper training set and calibration set
    split_idx = len(b_clean) // 2
    train_data = b_clean.iloc[:split_idx]
    cal_data = b_clean.iloc[split_idx:]

    model = IsolationForest(contamination="auto", random_state=42)
    model.fit(train_data)

    # Higher non-conformity score = more atypical
    cal_scores = -model.score_samples(cal_data)
    test_scores = -model.score_samples(c_clean)

    # Finite-sample conformal quantile threshold
    n_cal = len(cal_scores)
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    threshold = float(np.quantile(cal_scores, q_level))

    # Conformal p-values for every current record
    p_values = np.array([
        (1.0 + np.sum(cal_scores >= s)) / (n_cal + 1.0)
        for s in test_scores
    ])

    flagged_mask = p_values <= alpha
    empirical_flag_rate = round(float(flagged_mask.mean() * 100.0), 2)

    out_df = c_clean.copy()
    out_df["nonconformity_score"] = np.round(test_scores, 4)
    out_df["conformal_p_value"] = np.round(p_values, 4)
    out_df["conformal_decision"] = np.where(flagged_mask, f"REJECT (p <= {alpha})", "ACCEPT (In-Distribution)")

    summary = {
        "target_coverage_pct": round((1.0 - alpha) * 100.0, 1),
        "calibration_samples": int(n_cal),
        "conformal_threshold": round(threshold, 4),
        "empirical_rejection_pct": empirical_flag_rate,
    }
    return summary, out_df.sort_values("conformal_p_value").head(25)
