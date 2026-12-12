import pandas as pd


def answer_data_question(
    question: str,
    curr_df: pd.DataFrame,
    quality: dict,
    drift: dict,
    anomalies: dict,
    trust: dict,
) -> str:
    """Answers natural-language questions grounded in the live profiling metrics."""
    q = question.strip().lower()
    if not q:
        return "Ask a question about drift, missing values, anomalies, column stats, or deployment readiness."

    # 1. Deployment / Trust readiness
    if any(k in q for k in ["deploy", "ready", "safe", "trust", "score", "pass", "health"]):
        return (
            f"**Pipeline Status:** `{trust['status']}` with a composite Data Trust Score of **{trust['score']}/100**. "
            f"Completeness is **{quality['completeness_score']}%** across **{quality['row_count']}** rows, "
            f"with **{anomalies['anomaly_count']}** flagged anomalies."
        )

    # 2. Drift questions
    if any(k in q for k in ["drift", "shift", "psi", "ks", "changed", "different"]):
        if not drift:
            return "No baseline dataset is currently loaded, so drift comparison is inactive. Enable the demo dataset or upload `baseline.csv`."
        high_cols = [c for c, v in drift.items() if v.get("severity") == "HIGH"]
        ranked = sorted(
            drift.items(),
            key=lambda item: item[1].get("psi", item[1].get("js_divergence", 0.0)),
            reverse=True,
        )
        top_col, top_info = ranked[0]
        metric_val = top_info.get("psi", top_info.get("js_divergence", 0.0))
        metric_name = "PSI" if top_info.get("type") == "numerical" else "JS Divergence"
        return (
            f"**Most Drifted Feature:** `{top_col}` ({metric_name} = **{metric_val:.3f}**, severity: **{top_info.get('severity')}**). "
            f"Total HIGH-severity drifted columns: **{len(high_cols)}** ({', '.join(high_cols) if high_cols else 'None'})."
        )

    # 3. Missing values / Nulls
    if any(k in q for k in ["null", "missing", "nan", "empty", "complete"]):
        cols_info = quality.get("columns", {})
        missing_cols = {
            c: info["missing_pct"]
            for c, info in cols_info.items()
            if info.get("missing_pct", 0) > 0
        }
        if not missing_cols:
            return f"Zero missing values detected! Overall dataset completeness is **{quality['completeness_score']}%**."
        worst = max(missing_cols.items(), key=lambda x: x[1])
        breakdown = ", ".join(f"`{c}` ({pct}%)" for c, pct in missing_cols.items())
        return (
            f"**Missing Data Breakdown:** Overall completeness is **{quality['completeness_score']}%**. "
            f"Worst affected column is `{worst[0]}` with **{worst[1]}%** missing values. Affected columns: {breakdown}."
        )

    # 4. Anomalies / Outliers
    if any(k in q for k in ["anomal", "outlier", "weird", "suspicious", "flag", "isolation"]):
        count = anomalies.get("anomaly_count", 0)
        pct = anomalies.get("anomaly_pct", 0.0)
        records = anomalies.get("flagged_records", [])
        sample_note = ""
        if records and isinstance(records[0], dict):
            top_driver = records[0].get("top_feature", records[0].get("reason", ""))
            if top_driver:
                sample_note = f" Primary feature attribution driver on top flagged row: `{top_driver}`."
        return (
            f"**Anomaly Summary:** Isolation Forest flagged **{count}** rows (**{pct}%** of dataset) as multivariate outliers.{sample_note}"
        )

    # 5. Specific column lookup
    for col in curr_df.columns:
        if col.lower() in q:
            s = curr_df[col]
            if pd.api.types.is_numeric_dtype(s):
                return (
                    f"**Column `{col}` (Numeric):** Mean = **{s.mean():.2f}**, Median = **{s.median():.2f}**, "
                    f"Min = **{s.min():.2f}**, Max = **{s.max():.2f}**, Missing = **{s.isna().mean()*100:.1f}%**."
                )
            top_val = s.mode().iloc[0] if not s.mode().empty else "N/A"
            return (
                f"**Column `{col}` (Categorical):** **{s.nunique()}** unique categories, "
                f"most frequent = `{top_val}`, Missing = **{s.isna().mean()*100:.1f}%**."
            )

    return (
        f"Dataset has **{quality['row_count']}** rows and **{len(curr_df.columns)}** columns "
        f"({', '.join(curr_df.columns)}). Try asking about **drift**, **missing values**, **anomalies**, "
        f"**deployment readiness**, or mention a specific column name."
    )
