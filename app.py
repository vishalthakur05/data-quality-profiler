import streamlit as st
import pandas as pd
from src.ingestion import validate_schema
from src.quality_checks import run_quality_checks
from src.drift_detector import detect_drift
from src.anomaly_detector import detect_anomalies

st.set_page_config(page_title="Automated Data Quality & Anomaly Profiler", layout="wide")
st.title("Automated Data Quality & Anomaly Profiler")
st.caption("B.Tech CSE (AI) Final-Year Capstone | Statistical Drift, Schema & Multivariate Outlier Diagnostics")

col1, col2 = st.columns(2)
base_file = col1.file_uploader("Upload Baseline CSV (Reference Dataset)", type=["csv"])
curr_file = col2.file_uploader("Upload Current CSV (Target Dataset)", type=["csv"])

contamination = st.sidebar.slider("Isolation Forest Contamination", min_value=0.01, max_value=0.15, value=0.03, step=0.01)

if curr_file:
    curr_df = pd.read_csv(curr_file)
    quality = run_quality_checks(curr_df)
    anomalies = detect_anomalies(curr_df, contamination=contamination)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Rows", quality["row_count"])
    m2.metric("Completeness Score", f"{quality['completeness_score']}%")
    m3.metric("Duplicate Rows", quality["duplicate_rows"])
    m4.metric("Anomalies Flagged", f"{anomalies['anomaly_count']} ({anomalies['anomaly_pct']}%)")

    st.subheader("1. Column Quality & Missingness Profile")
    st.dataframe(pd.DataFrame(quality["columns"]).T, use_container_width=True)

    if base_file:
        base_df = pd.read_csv(base_file)
        schema = validate_schema(base_df, curr_df)
        if not schema["is_compatible"]:
            st.warning(f"Schema Mismatch Detected: {schema}")

        drift = detect_drift(base_df, curr_df)
        st.subheader("2. Data Drift Analysis (Baseline vs. Current)")
        drift_rows = []
        for col, info in drift.items():
            row = {"column": col, "type": info["type"], "severity": info["severity"], "drift_detected": info["drift_detected"]}
            if info["type"] == "numerical":
                row["psi"] = info["psi"]
                row["ks_statistic"] = info["ks_statistic"]
                row["p_value"] = info["p_value"]
            else:
                row["js_divergence"] = info["js_divergence"]
            drift_rows.append(row)
        st.dataframe(pd.DataFrame(drift_rows), use_container_width=True)

    st.subheader("3. Multivariate Anomalies (Isolation Forest + Feature Attribution)")
    if anomalies["flagged_records"]:
        st.dataframe(pd.DataFrame(anomalies["flagged_records"]), use_container_width=True)
    else:
        st.success("No multivariate anomalies detected above threshold.")
else:
    st.info("Upload `data/current.csv` (and optionally `data/baseline.csv`) from the project folder to run the profiler.")
