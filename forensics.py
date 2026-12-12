import math
import numpy as np
import pandas as pd


BENFORD_PROBS = {d: math.log10(1 + 1 / d) for d in range(1, 10)}


def run_benford_forensics(df: pd.DataFrame) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    """Evaluates numeric columns against Benford's Law first-digit distribution."""
    summary_rows = []
    digit_charts = {}

    for col in df.select_dtypes(include=[np.number]).columns:
        vals = df[col].dropna().abs()
        vals = vals[vals >= 10]  # Multi-order values yield reliable leading digits
        if len(vals) < 50 or vals.nunique() < 15:
            continue

        first_digits = vals.astype(str).str.lstrip("0.").str[0]
        first_digits = first_digits[first_digits.isin([str(d) for d in range(1, 10)])].astype(int)
        if len(first_digits) < 50:
            continue

        obs_counts = first_digits.value_counts(normalize=True)
        obs_freqs = [float(obs_counts.get(d, 0.0)) for d in range(1, 10)]
        exp_freqs = [BENFORD_PROBS[d] for d in range(1, 10)]

        mad = float(np.mean([abs(o - e) for o, e in zip(obs_freqs, exp_freqs)]))
        if mad < 0.015:
            conformity = "CONFORMS (Natural)"
        elif mad < 0.025:
            conformity = "MARGINAL (Review)"
        else:
            conformity = "NON-CONFORMING (Synthetic / Tampered)"

        summary_rows.append({
            "column": col,
            "sample_size": int(len(first_digits)),
            "mad_score": round(mad, 4),
            "forensic_verdict": conformity,
        })

        digit_charts[col] = pd.DataFrame(
            {
                "Observed (%)": [round(x * 100, 2) for x in obs_freqs],
                "Benford Expected (%)": [round(x * 100, 2) for x in exp_freqs],
            },
            index=[str(d) for d in range(1, 10)],
        )

    return summary_rows, digit_charts
