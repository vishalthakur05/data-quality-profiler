def compute_trust_score(quality: dict, drift: dict, anomalies: dict, schema: dict | None = None) -> dict:
    """Computes a weighted 0-100 Data Trust Score and status badge."""
    score = 100.0

    # 1. Completeness penalty (up to -35 pts)
    completeness = float(quality.get("completeness_score", 100.0))
    score -= max(0.0, (100.0 - completeness) * 1.5)

    # 2. Duplicate rows penalty (up to -10 pts)
    row_count = max(1, int(quality.get("row_count", 1)))
    dup_rate = (int(quality.get("duplicate_rows", 0)) / row_count) * 100.0
    score -= min(10.0, dup_rate * 2.0)

    # 3. Drift penalty (-12 pts per HIGH drift column, -5 pts per MEDIUM)
    for info in drift.values():
        sev = info.get("severity", "LOW")
        if sev == "HIGH":
            score -= 12.0
        elif sev == "MEDIUM":
            score -= 5.0

    # 4. Anomaly penalty (up to -15 pts)
    anomaly_pct = float(anomalies.get("anomaly_pct", 0.0))
    score -= min(15.0, anomaly_pct * 2.0)

    # 5. Schema mismatch penalty (-25 pts)
    if schema and not schema.get("is_compatible", True):
        score -= 25.0

    final_score = round(max(0.0, min(100.0, score)), 1)

    if final_score >= 85:
        status, color = "HEALTHY — READY FOR PRODUCTION", "#10b981"
    elif final_score >= 60:
        status, color = "WARNING — REVIEW DRIFT & ANOMALIES", "#f59e0b"
    else:
        status, color = "CRITICAL — PIPELINE GATED", "#ef4444"

    return {"score": final_score, "status": status, "color": color}
