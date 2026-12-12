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
from counterfactuals import explain_counterfactuals
from forensics import run_benford_forensics
from ml_impact import simulate_downstream_ml_impact
from graph_drift import detect_correlation_fractures
from entropy_profiler import profile_information_entropy
from lineage_seal import generate_lineage_certificate
from test_synth import synthesize_pytest_code

st.set_page_config(page_title="Autonomous Data Quality & Anomaly Profiler", layout="wide")

# Custom Enterprise Observability Header
st.markdown(
    """
    <style>
    .hero-header {
        background: linear-gradient(135deg, #090d16 0%, #1e293b 55%, #0f766e 100%);
        padding: 24px 28px;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 18px;
        border: 1px solid rgba(255,255,255,0.10);
    }
    .hero-header h1 { margin: 0; font-size: 30px; font-weight: 800; letter-spacing: -0.02em; color: #ffffff; }
    .hero-header p { margin: 6px 0 0 0; font-size: 14px; color: #cbd5e1; }
    .pill {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: 11px; font-weight: 700; background: rgba(255,255,255,0.14);
        color: #5eead4; margin-right: 6px; margin-top: 10px;
    }
    </style>
    <div class="hero-header">
        <h1>Automated Data Quality &amp; Anomaly Profiler</h1>
        <p>Full-Spectrum Observability • Counterfactual Outlier Repair • Benford Forensics • Correlation-Graph Fracture • SHA-256 Lineage</p>
        <span class="pill">PSI / KS / JS Drift</span>
        <span class="pill">Counterfactual Isolation Forest</span>
        <span class="pill">Benford's Law &amp; Shannon Entropy</span>
        <span class="pill">Correlation Graph Fracture</span>
        <span class="pill">SHA-256 Lineage &amp; Pytest Synth</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
st.sidebar.header("Control Center")
use_demo = st.sidebar.toggle("Load Built-in Demo Dataset (`data/*.csv`)", value=True)
contamination = st.sidebar.slider("Isolation Forest Contamination", min_value=0.01, max_value=0.15, value=0.03, step=0.01)
st.sidebar.divider()
st.sidebar.markdown("**Author:** Vishal Singh (`Gf202346545`)")
st.sidebar.markdown("**GitHub:** `vishalthakur05/data-quality-profiler`")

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
        <div style="padding:18px 24px; border-radius:12px; border-left:8px solid {trust['color']};
                    background-color:rgba(128,128,128,0.08); margin-bottom:16px;">
            <div style="font-size:12px; text-transform:uppercase; letter-spacing:0.08em; opacity:0.8;">
                Composite Pipeline Data Trust Score — {dataset_label}
            </div>
            <div style="font-size:32px; font-weight:800; color:{trust['color']}; margin:4px 0;">
                {trust['score']} / 100 &nbsp;•&nbsp; {trust['status']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Rows", quality["row_count"])
    m2.metric("Completeness", f"{quality['completeness_score']}%")
    m3.metric("Duplicate Rows", quality["duplicate_rows"])
    m4.metric("Anomalies", f"{anomalies['anomaly_count']} ({anomalies['anomaly_pct']}%)")
    high_drift_count = sum(1 for v in drift.values() if v.get("severity") == "HIGH")
    m5.metric("High-Drift Cols", high_drift_count)

    # Dual Export Action Bar: HTML Audit Report + Cryptographic SHA-256 Lineage Certificate
    exp1, exp2 = st.columns(2)
    html_report = build_html_report(dataset_label, quality, drift, anomalies, insights)
    exp1.download_button(
        label="Download Executive HTML Audit Report",
        data=html_report,
        file_name="data_quality_audit_report.html",
        mime="text/html",
    )
    lineage_cert = generate_lineage_certificate(dataset_label, curr_df, trust, quality, base_df)
    exp2.download_button(
        label="Download SHA-256 Lineage & Governance Certificate (.json)",
        data=lineage_cert,
        file_name="data_lineage_certificate.json",
        mime="application/json",
    )

    # Interactive "Ask Your Data" Copilot with 1-Click Preset Chips
    st.subheader("Ask Your Data — Observability Copilot")
    chip_cols = st.columns(4)
    preset_q = ""
    if chip_cols[0].button("Which column drifted most?"):
        preset_q = "Which column drifted the most?"
    if chip_cols[1].button("Where are missing values?"):
        preset_q = "Where are the missing values?"
    if chip_cols[2].button("Explain anomalies"):
        preset_q = "Explain the anomalies"
    if chip_cols[3].button("Safe to deploy?"):
        preset_q = "Is this dataset safe to deploy?"

    user_question = st.text_input(
        "Or type your own question about this dataset:",
        value=preset_q,
        placeholder="e.g., What is the average income? or Which column drifted most?",
    )
    if user_question:
        st.info(answer_data_question(user_question, curr_df, quality, drift, anomalies, trust))

    st.divider()

    # 8-Tab Full Observability, Forensics & Frontier Analytics Suite
    (
        tab_overview,
        tab_counterfactual,
        tab_benford,
        tab_graph_entropy,
        tab_ml,
        tab_clean,
        tab_contract,
        tab_chaos,
    ) = st.tabs([
        "1. Drift & Anomaly Visuals",
        "2. Counterfactual Repair",
        "3. Benford Forensics",
        "4. Graph Fracture & Entropy",
        "5. Downstream ML Impact",
        "6. Self-Healing Cleaner",
        "7. Contracts & Pytest Synth",
        "8. Chaos Sandbox & Alerts",
    ])

    with tab_overview:
        st.markdown("#### Column Quality & Missingness Profile")
        st.dataframe(pd.DataFrame(quality["columns"]).T, width="stretch")

        if base_df is not None:
            if schema and not schema["is_compatible"]:
                st.warning(f"Schema Mismatch Detected: {schema}")

            st.markdown("#### Statistical Data Drift (Baseline vs. Current)")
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
                    st.bar_chart(pd.concat([base_counts, curr_counts], axis=1).fillna(0))

        st.markdown("#### Multivariate Anomalies (2D Scatter & Flagged Records)")
        scatter_res = build_anomaly_scatter_df(curr_df, anomalies.get("flagged_records", []))
        if scatter_res is not None:
            plot_df, x_col, y_col = scatter_res
            st.scatter_chart(plot_df, x=x_col, y=y_col, color="Status")

        if anomalies["flagged_records"]:
            st.dataframe(pd.DataFrame(anomalies["flagged_records"]), width="stretch")

        st.markdown("#### Plain-English Root-Cause Diagnostics")
        for item in insights:
            st.markdown(f"- {item}")

    with tab_counterfactual:
        st.markdown("#### Counterfactual Minimal-Change Anomaly Flipper")
        st.caption(
            "Computes the smallest single-feature adjustment required to move each Isolation Forest outlier back inside the normal decision boundary."
        )
        cf_rows = explain_counterfactuals(curr_df, anomalies.get("flagged_records", []), contamination=contamination)
        if cf_rows:
            st.success(f"Computed minimal counterfactual repair paths for {len(cf_rows)} anomalous record(s):")
            st.dataframe(pd.DataFrame(cf_rows), width="stretch")
        else:
            st.info("No single-feature counterfactual repairs needed or insufficient numeric columns.")

    with tab_benford:
        st.markdown("#### Benford's Law First-Digit Forensic Integrity Audit")
        st.caption(
            "Detects fabricated, manually rounded, or synthetically tampered numeric columns by comparing leading-digit frequencies against Benford's logarithmic law."
        )
        benford_summary, benford_charts = run_benford_forensics(curr_df)
        if benford_summary:
            st.dataframe(pd.DataFrame(benford_summary), width="stretch")
            chosen_b_col = st.selectbox("Inspect First-Digit Frequency Curve:", list(benford_charts.keys()))
            st.bar_chart(benford_charts[chosen_b_col])
        else:
            st.info("No multi-order numeric columns with >= 50 rows eligible for Benford's Law analysis.")

    with tab_graph_entropy:
        st.markdown("#### Correlation-Graph Structural Fracture Detector")
        st.caption(
            "Detects hidden relational corruption where individual column histograms look normal, but inter-column correlations have fractured."
        )
        if base_df is not None:
            graph_res = detect_correlation_fractures(base_df, curr_df)
            st.metric("Frobenius Correlation Fracture Score", graph_res["frobenius_fracture"])
            if graph_res["fractured_pairs"]:
                st.warning(f"Detected {len(graph_res['fractured_pairs'])} fractured feature pair(s):")
                st.dataframe(pd.DataFrame(graph_res["fractured_pairs"]), width="stretch")
            else:
                st.success("All pairwise feature correlations remain structurally intact.")
        else:
            st.info("Enable built-in demo dataset or upload `baseline.csv` to compare correlation graphs.")

        st.divider()
        st.markdown("#### Shannon Information Entropy & LZ77 Compression Complexity")
        st.caption(
            "Measures bit-level information density and zlib compression ratio per column to catch hidden repetitive padding or bot-generated strings."
        )
        entropy_rows = profile_information_entropy(curr_df)
        if entropy_rows:
            st.dataframe(pd.DataFrame(entropy_rows), width="stretch")

    with tab_ml:
        st.markdown("#### Downstream ML Model Degradation Simulator")
        st.caption(
            "Trains a surrogate Random Forest model on Baseline data and measures real-world accuracy/R2 loss when evaluated on Current data."
        )
        if base_df is not None:
            ml_res = simulate_downstream_ml_impact(base_df, curr_df)
            if ml_res:
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric(f"Baseline {ml_res['metric_name']}", f"{ml_res['baseline_score']}%")
                mc2.metric(f"Current {ml_res['metric_name']}", f"{ml_res['current_score']}%")
                mc3.metric("Performance Degradation", f"{ml_res['degradation_pct']}%", delta=f"{-ml_res['degradation_pct']}%")
                st.info(
                    f"Surrogate model predicting `{ml_res['target_column']}` from features `{', '.join(ml_res['features_used'])}`."
                )
            else:
                st.warning("Insufficient shared columns or rows to run downstream ML simulation.")
        else:
            st.info("Enable the built-in demo dataset or upload `baseline.csv` to simulate downstream ML degradation.")

    with tab_clean:
        st.markdown("#### Self-Healing Auto-Remediation Pipeline")
        c_dup = st.checkbox("Drop Exact Duplicate Rows", value=True)
        c_imp = st.checkbox("Impute Missing Values (Median / Mode)", value=True)
        c_cap = st.checkbox("Cap Extreme Outliers (3x IQR Winsorization)", value=True)

        if st.button("Run Auto-Remediation Now"):
            cleaned_df, audit_log = auto_remediate(curr_df, drop_duplicates=c_dup, impute_missing=c_imp, cap_outliers=c_cap)
            cleaned_quality = run_quality_checks(cleaned_df)
            cleaned_anomalies = detect_anomalies(cleaned_df, contamination=contamination)
            cleaned_trust = compute_trust_score(cleaned_quality, {}, cleaned_anomalies)

            st.success(
                f"Applied {len(audit_log)} repair action(s)! Trust Score jumped: {trust['score']} -> {cleaned_trust['score']} / 100"
            )
            if audit_log:
                st.dataframe(pd.DataFrame(audit_log), width="stretch")

            st.download_button(
                label="Download Healed Dataset (cleaned_dataset.csv)",
                data=cleaned_df.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_dataset.csv",
                mime="text/csv",
            )

    with tab_contract:
        st.markdown("#### Zero-Config YAML Data Contracts & Automated Pytest Generator")
        c1, c2, c3 = st.columns(3)
        if c1.button("1. Learn YAML Contract"):
            contract = generate_contract(ref_df, "data_contract.yaml")
            st.success("Generated data_contract.yaml")
            st.code(yaml.safe_dump(contract, sort_keys=False), language="yaml")

        if c2.button("2. Validate Against Contract"):
            try:
                violations = validate_contract(curr_df, "data_contract.yaml")
                if not violations:
                    st.success("All contract rules passed with zero violations!")
                else:
                    st.error(f"{len(violations)} contract violation(s) detected:")
                    st.dataframe(pd.DataFrame(violations), width="stretch")
            except FileNotFoundError:
                st.warning("Click '1. Learn YAML Contract' first to generate data_contract.yaml.")

        if c3.button("3. Synthesize Pytest CI Suite"):
            pytest_code = synthesize_pytest_code(ref_df)
            st.success("Synthesized standalone pytest validation script:")
            st.code(pytest_code, language="python")
            st.download_button(
                label="Download test_data_quality.py",
                data=pytest_code,
                file_name="test_data_quality.py",
                mime="text/x-python",
            )

    with tab_chaos:
        st.markdown("#### Interactive Chaos & Drift Sandbox")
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

            for item in explain_findings(ref_df, sim_df, sim_drift, sim_anomalies["anomaly_count"]):
                st.warning(item)

        st.divider()
        st.markdown("#### Live Slack / Discord Webhook Alerts")
        webhook_url = st.text_input("Incoming Slack or Discord Webhook URL", type="password")
        if st.button("Send Test Alert Now"):
            ok = send_webhook_alert(webhook_url, dataset_label, insights, strict_passed=False)
            if ok:
                st.success("Webhook alert dispatched successfully!")
            else:
                st.error("Failed to send alert. Verify your webhook URL.")
else:
    st.info("Enable 'Load Built-in Demo Dataset' in the sidebar or upload your own CSV files above.")