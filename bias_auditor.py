import numpy as np
import pandas as pd


def audit_demographic_bias(df: pd.DataFrame) -> list[dict]:
    """Audits categorical segments for representation skew and EEOC 80%-rule disparate impact."""
    cat_cols = [
        c for c in df.select_dtypes(exclude=[np.number]).columns
        if 2 <= df[c].nunique(dropna=True) <= 15
    ]
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not cat_cols:
        return []

    outcome_col = num_cols[-1] if num_cols else None
    median_outcome = float(df[outcome_col].median()) if outcome_col else None

    audit_rows = []
    for g_col in cat_cols:
        counts = df[g_col].dropna().value_counts(normalize=True)
        min_share = float(counts.min())
        max_share = float(counts.max())
        rep_ratio = min_share / max_share if max_share > 0 else 1.0

        disparate_impact = 1.0
        if outcome_col and median_outcome is not None:
            valid = df[[g_col, outcome_col]].dropna()
            rates = valid.groupby(g_col)[outcome_col].apply(lambda s: (s >= median_outcome).mean())
            if not rates.empty and rates.max() > 0:
                disparate_impact = float(rates.min() / rates.max())

        verdict = (
            "FAIR (Passes 80% Rule)"
            if disparate_impact >= 0.80 and rep_ratio >= 0.25
            else "BIAS ALERT (< 80% Parity)"
        )

        audit_rows.append({
            "segment_column": g_col,
            "groups_evaluated": int(len(counts)),
            "min_group_share_pct": round(min_share * 100, 1),
            "disparate_impact_ratio": round(disparate_impact, 3),
            "fairness_verdict": verdict,
        })

    return audit_rows
