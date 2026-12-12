from pathlib import Path
import streamlit as st
import pandas as pd
import yaml

from src.ingestion import validate_schema
from src.quality_checks import run_quality_checks
from src.drift_detector import detect_drift
from src.anomaly_detector import detect_anomalies
from contracts import generate_contract, validate_contract
from explainer import explain_findings
from alerts import send_webhook_alert
from chaos import inject_chaos
from remediator import auto_remediate
from html_reporter import build_html_report
from trust_score import compute_trust_score
from copilot import answer_data_question
from visualizer import build_numeric_comparison_bins, build_anomaly_scatter_df

st.set_page_config(page_title="Automated Data Quality & Anomaly Profiler", layout="wide")

st.title("Automated Data Quality & Anomaly Profiler")
st.caption("B.Tech CSE (AI) Final-Year Capstone | Interactive Data Observability, Copilot Q&A, Self-Healing & Chaos Sandbox")

# Sidebar Controls + 1-Click Instant Demo Mode
st.sidebar.header("Profiler Controls")
use_demo = st.sidebar.toggle("Load Built-in Demo Dataset (`data/*.csv`)", value=True)
contamination = st.sidebar.slider("Isolation Forest Contamination", min_value=0.01, max_value=0.15, value=0.03, step=0.01)

col1, col2 = st.columns(2)
base_file = col1.file_uploader("Upload Custom Baseline CSV (Optional)", type=["csv"])
curr_file = col2.file_uploader("Upload Custom Current CSV (Optional)", type=["csv"])

curr_df = None
base_df = None
dataset_label = "current.csv"

if curr_file is not None:
    curr_df = pd.read_csv(curr_file)
    dataset_label = curr_file.name
    if base_file is not None:
        base_df = pd.read_csv(base_file)
elif use_demo and Path("data/current.csv").exists():
    curr_df = pd.read_csv("data/current.csv")
    dataset_label = "data/current.csv (Built-in Demo)"
    if Path("data/baseline.csv").exists():
        base_df = pd.read_csv("data/baseline.csv")

if curr_df is not None:
    ref_df = base_df if base_df is not None else curr_df

    quality = run_quality_checks(curr_df)
    anomalies = detect_anomalies(curr_df, contamination=contamination)
    drift = detect_drift(base_df, curr_df) if base_df is not None else {}
    schema = validate_schema(base_df, curr_df) if base_df is not None else None
    trust = compute_trust_score(quality, drift, anomalies, schema)

    insights = explain_findings(
        baseline_df=ref_df,
        current_df=curr_df,
        drift_results=drift,
        anomaly_count=anomalies["anomaly_count"],
    )

    # Composite Data Trust Score Banner
    st.markdown(
        f"""
        <div style="padding:18px 24px; border-radius:10px; border-left:8px solid {trust['color']};
                    background-color:rgba(128,128,128,0.08); margin-bottom:18px;">
            <div style="font-size:13px; text-transform:uppercase; letter-spacing:0.06em; opacity:0.8;">
                Composite Pipeline Data Trust Score — {dataset_label}
            </div>
            <div style="font-size:32px; font-weight:800; color:{trust['color']}; margin:4px 0;">
                {trust['score']} / 100 &nbsp;•&nbsp; {trust['status']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Rows", quality["row_count"])
    m2.metric("Completeness Score", f"{quality['completeness_score']}%")
    m3.metric("Duplicate Rows", quality["duplicate_rows"])
    m4.metric("Anomalies Flagged", f"{anomalies['anomaly_count']} ({anomalies['anomaly_pct']}%)")

    html_report = build_html_report(dataset_label, quality, drift, anomalies, insights)
    st.download_button(
        label="Download Standalone HTML Audit Report",
        data=html_report,
        file_name="data_quality_audit_report.html",
        mime="text/html",
    )

    # Interactive "Ask Your Data" Copilot Bar
    st.subheader("Ask Your Data — Interactive Observability Copilot")
    q_col1, q_col2 = st.columns([4, 1])
    user_question = q_col1.text_input(
        "Ask a question about drift, missing values, anomalies, or deployment readiness:",
        placeholder="e.g., Which column drifted the most? or Is this dataset safe to deploy?",
    )
    if user_question:
        st.info(answer_data_question(user_question, curr_df, quality, drift, anomalies, trust))

    st.subheader("1. Column Quality & Missingness Profile")
    st.dataframe(pd.DataFrame(quality["columns"]).T, width="stretch")

    if base_df is not None:
        if schema and not schema["is_compatible"]:
            st.warning(f"Schema Mismatch Detected: {schema}")

        st.subheader("2. Data Drift Analysis & Distribution Overlay (Baseline vs. Current)")
        drift_rows = []
        for col, info in drift.items():
            row = {
                "column": col,
                "type": info["type"],
                "severity": info["severity"],
                "drift_detected": info["drift_detected"],
            }
            if info["type"] == "numerical":
                row["psi"] = info["psi"]
                row["ks_statistic"] = info["ks_statistic"]
                row["p_value"] = info["p_value"]
            else:
                row["js_divergence"] = info["js_divergence"]
            drift_rows.append(row)
        st.dataframe(pd.DataFrame(drift_rows), width="stretch")

        shared_cols = [c for c in curr_df.columns if c in base_df.columns]
        if shared_cols:
            selected_col = st.selectbox("Visualize Distribution Shift for Column:", shared_cols)
            if pd.api.types.is_numeric_dtype(curr_df[selected_col]):
                bins_df = build_numeric_comparison_bins(base_df[selected_col], curr_df[selected_col])
                if not bins_df.empty:
                    st.bar_chart(bins_df)
            else:
                base_counts = base_df[selected_col].value_counts(normalize=True).rename("Baseline")
                curr_counts = curr_df[selected_col].value_counts(normalize=True).rename("Current")
                dist_chart_df = pd.concat([base_counts, curr_counts], axis=1).fillna(0)
                st.bar_chart(dist_chart_df)

    st.subheader("3. Multivariate Anomalies (Isolation Forest + Scatter Map)")
    scatter_res = build_anomaly_scatter_df(curr_df, anomalies.get("flagged_records", []))
    if scatter_res is not None:
        plot_df, x_col, y_col = scatter_res
        st.scatter_chart(plot_df, x=x_col, y=y_col, color="Status")

    if anomalies["flagged_records"]:
        st.dataframe(pd.DataFrame(anomalies["flagged_records"]), width="stretch")
    else:
        st.success("No multivariate anomalies detected above threshold.")

    st.divider()
    st.subheader("4. Self-Healing, Contracts & Observability Suite")

    tab_explain, tab_clean, tab_contract, tab_chaos, tab_alerts = st.tabs([
        "Root-Cause Explainer",
        "Auto-Remediation & Cleaner",
        "Zero-Config Data Contracts",
        "Chaos & Drift Sandbox",
        "Live Webhook Alerts",
    ])

    with tab_explain:
        st.markdown("Automated plain-English diagnostics translating statistical shifts into actionable root causes:")
        for item in insights:
            st.markdown(f"- {item}")

    with tab_clean:
        st.markdown("Automatically repair missing values, remove duplicates, and clamp extreme outliers:")
        c_dup = st.checkbox("Drop Exact Duplicate Rows", value=True)
        c_imp = st.checkbox("Impute Missing Values (Median / Mode)", value=True)
        c_cap = st.checkbox("Cap Extreme Outliers (3x IQR Winsorization)", value=True)

        if st.button("Run Auto-Remediation Pipeline"):
            cleaned_df, audit_log = auto_remediate(curr_df, drop_duplicates=c_dup, impute_missing=c_imp, cap_outliers=c_cap)
            cleaned_quality = run_quality_checks(cleaned_df)
            cleaned_anomalies = detect_anomalies(cleaned_df, contamination=contamination)
            cleaned_trust = compute_trust_score(cleaned_quality, {}, cleaned_anomalies)

            st.success(
                f"Applied {len(audit_log)} repair action(s)! "
                f"Trust Score jumped from {trust['score']} → {cleaned_trust['score']} / 100"
            )
            if audit_log:
                st.dataframe(pd.DataFrame(audit_log), width="stretch")

            st.download_button(
                label="Download Cleaned Dataset (cleaned_dataset.csv)",
                data=cleaned_df.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_dataset.csv",
                mime="text/csv",
            )

    with tab_contract:
        st.markdown("Automatically learn validation rules from your baseline dataset and enforce them on incoming batches.")
        c1, c2 = st.columns(2)
        if c1.button("Learn Contract from Baseline"):
            contract = generate_contract(ref_df, "data_contract.yaml")
            st.success("Saved data_contract.yaml")
            st.code(yaml.safe_dump(contract, sort_keys=False), language="yaml")

        if c2.button("Validate Current Dataset Against Contract"):
            try:
                violations = validate_contract(curr_df, "data_contract.yaml")
                if not violations:
                    st.success("All contract rules passed with zero violations!")
                else:
                    st.error(f"{len(violations)} contract violation(s) detected:")
                    st.dataframe(pd.DataFrame(violations), width="stretch")
            except FileNotFoundError:
                st.warning("Click 'Learn Contract from Baseline' first to generate data_contract.yaml.")

    with tab_chaos:
        st.markdown("Inject synthetic missingness, distribution drift, and extreme outliers on the fly to stress-test the profiler:")
        s1, s2, s3 = st.columns(3)
        null_pct = s1.slider("Inject Nulls (%)", 0, 50, 15) / 100.0
        drift_sig = s2.slider("Mean Shift (Sigma)", -3.0, 3.0, 1.5, 0.25)
        outlier_pct = s3.slider("Inject Outliers (%)", 0, 20, 5) / 100.0

        if st.button("Run Chaos Simulation"):
            sim_df = inject_chaos(ref_df, null_rate=null_pct, drift_sigma=drift_sig, outlier_rate=outlier_pct)
            sim_quality = run_quality_checks(sim_df)
            sim_drift = detect_drift(ref_df, sim_df)
            sim_anomalies = detect_anomalies(sim_df, contamination=contamination)
            sim_trust = compute_trust_score(sim_quality, sim_drift, sim_anomalies)

            sm1, sm2, sm3, sm4 = st.columns(4)
            sm1.metric("Simulated Trust Score", f"{sim_trust['score']}/100")
            sm2.metric("Simulated Completeness", f"{sim_quality['completeness_score']}%")
            sm3.metric("High-Drift Columns", sum(1 for v in sim_drift.values() if v.get("severity") == "HIGH"))
            sm4.metric("Simulated Anomalies", sim_anomalies["anomaly_count"])

            sim_insights = explain_findings(ref_df, sim_df, sim_drift, sim_anomalies["anomaly_count"])
            for item in sim_insights:
                st.warning(item)

    with tab_alerts:
        st.markdown("Dispatch formatted CI/CD failure alerts directly to a Slack or Discord channel:")
        webhook_url = st.text_input("Incoming Slack or Discord Webhook URL", type="password")
        if st.button("Send Test Alert Now"):
            ok = send_webhook_alert(webhook_url, dataset_label, insights, strict_passed=False)
            if ok:
                st.success("Webhook alert dispatched successfully!")
            else:
                st.error("Failed to send alert. Verify your webhook URL.")
else:
    st.info("Enable 'Load Built-in Demo Dataset' in the sidebar or upload your own CSV files above.")