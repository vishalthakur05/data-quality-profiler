import pandas as pd


def explain_findings(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    drift_results: dict,
    anomaly_count: int,
    contract_violations: list[dict] | None = None,
) -> list[str]:
    """Generates plain-English root-cause diagnostics from profiling metrics."""
    insights = []

    for col in current_df.columns:
        curr_null = current_df[col].isna().mean()
        base_null = baseline_df[col].isna().mean() if col in baseline_df.columns else 0.0
        delta = curr_null - base_null
        if delta > 0.05:
            insights.append(
                f"**Completeness Drop in `{col}`:** Missing values surged from {base_null:.1%} to "
                f"{curr_null:.1%} (+{delta:.1%}), likely caused by an upstream schema or ingestion break."
            )

    for col, metrics in drift_results.items():
        psi = metrics.get("psi", 0.0) if isinstance(metrics, dict) else 0.0
        if psi >= 0.25 and col in baseline_df.columns and col in current_df.columns:
            if pd.api.types.is_numeric_dtype(current_df[col]):
                base_mean = baseline_df[col].mean()
                curr_mean = current_df[col].mean()
                direction = "upward" if curr_mean > base_mean else "downward"
                diff = abs(curr_mean - base_mean)
                insights.append(
                    f"**Severe Drift in `{col}` (PSI = {psi:.3f}):** Distribution shifted {direction} "
                    f"by {diff:.2f} units (baseline mean: {base_mean:.2f} -> current mean: {curr_mean:.2f})."
                )
            else:
                top_curr = current_df[col].mode().iloc[0] if not current_df[col].mode().empty else "N/A"
                insights.append(
                    f"**Category Shift in `{col}` (PSI = {psi:.3f}):** Dominant category shifted toward `{top_curr}`."
                )

    total_rows = len(current_df)
    if total_rows > 0 and anomaly_count > 0:
        pct = (anomaly_count / total_rows) * 100
        severity = "High" if pct > 5.0 else "Moderate"
        insights.append(
            f"**{severity} Outlier Concentration:** Isolation Forest flagged {anomaly_count} rows "
            f"({pct:.1f}% of batch) exhibiting multi-feature Z-score deviations."
        )

    if contract_violations:
        insights.append(
            f"**Data Contract Breached:** {len(contract_violations)} contract rule(s) failed validation "
            f"(first failure: `{contract_violations[0]['column']}` — {contract_violations[0]['detail']})."
        )

    if not insights:
        insights.append("**Healthy Pipeline:** No significant missing-value spikes, distributional drift, or contract violations detected.")

    return insights
