from pathlib import Path
import json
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
from sql_explorer import run_sql_on_dataframes
from privacy_guard import scan_and_mask_pii
from run_ledger import log_profiler_run, seed_7day_history, load_run_history
from nutrition_label import generate_nutrition_label_svg
from bias_auditor import audit_demographic_bias
from synth_twin import generate_synthetic_twin
from causal_discovery import discover_causal_dag
from etl_codegen import synthesize_etl_script
from zk_proof import generate_zk_commitment, verify_zk_commitment
from optimal_transport import compute_sinkhorn_wasserstein
from conformal_engine import run_conformal_calibration
from topology_audit import compute_topological_betti_numbers
from safe_io import load_extreme_file
from scale_engine import fingerprint_dataframe, run_parallel_batch_profile

st.set_page_config(page_title="Autonomous Data Quality & Anomaly Profiler", layout="wide")


@st.cache_data(ttl=1800, show_spinner=False)
def cached_core_analysis(curr_hash: str, base_hash: str, curr_df: pd.DataFrame, base_df: pd.DataFrame | None, contamination: float):
    """Caches heavy profiling computations across concurrent user interactions."""
    ref_df = base_df if (base_df is not None and not base_df.empty) else curr_df
    quality = run_quality_checks(curr_df)
    try:
        anomalies = detect_anomalies(curr_df, contamination=contamination)
    except Exception:
        anomalies = {"anomaly_count": 0, "anomaly_pct": 0.0, "flagged_records": []}

    try:
        drift = detect_drift(base_df, curr_df) if (base_df is not None and not base_df.empty) else {}
    except Exception:
        drift = {}

    try:
        schema = validate_schema(base_df, curr_df) if (base_df is not None and not base_df.empty) else None
    except Exception:
        schema = None

    trust = compute_trust_score(quality, drift, anomalies, schema)
    pii_findings, masked_df = scan_and_mask_pii(curr_df)
    insights = explain_findings(
        baseline_df=ref_df,
        current_df=curr_df,
        drift_results=drift,
        anomaly_count=anomalies["anomaly_count"],
    )
    return quality, anomalies, drift, schema, trust, pii_findings, masked_df, insights


# Enterprise Observability Hero Banner
st.markdown(
    """
    <style>
    .hero-header {
        background: linear-gradient(135deg, #090d16 0%, #1e293b 50%, #0f766e 100%);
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
        <p>High-Concurrency Enterprise Edition • Parallel Multi-File Batch Engine • FastAPI REST Microservice • Cached Observability Suite</p>
        <span class="pill">Multi-Worker Parallel Fleet</span>
        <span class="pill">SHA-256 Cached Compute</span>
        <span class="pill">500 MB Extreme-File Guard</span>
        <span class="pill">FastAPI REST + Docker</span>
        <span class="pill">Optimal Transport &amp; Conformal</span>
        <span class="pill">Causal DAG &amp; ZK-Proofs</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
st.sidebar.header("Control Center")
use_demo = st.sidebar.toggle("Load Built-in Demo Dataset (`data/*.csv`)", value=True)
contamination = st.sidebar.slider("Isolation Forest Contamination", min_value=0.01, max_value=0.15, value=0.03, step=0.01)
max_rows_cap = st.sidebar.select_slider("Extreme-File Row Sample Cap", options=[10_000, 25_000, 50_000, 100_000], value=50_000)
st.sidebar.divider()
st.sidebar.markdown("**Author:** Vishal Singh (`Gf202346545`)")
st.sidebar.markdown("**GitHub:** `vishalthakur05/data-quality-profiler`")

SUPPORTED_TYPES = ["csv", "tsv", "txt", "xlsx", "xls", "parquet", "json"]
col1, col2 = st.columns(2)
base_file = col1.file_uploader("Upload Custom Baseline (CSV, Excel, Parquet, JSON)", type=SUPPORTED_TYPES)
curr_file = col2.file_uploader("Upload Custom Current (CSV, Excel, Parquet, JSON)", type=SUPPORTED_TYPES)

curr_df = None
base_df = None
dataset_label = "current.csv"
io_warnings = []

if curr_file is not None:
    curr_df, c_notes = load_extreme_file(curr_file, curr_file.name, max_rows=max_rows_cap)
    dataset_label = curr_file.name
    io_warnings.extend([f"[Current] {n}" for n in c_notes])
    if base_file is not None:
        base_df, b_notes = load_extreme_file(base_file, base_file.name, max_rows=max_rows_cap)
        io_warnings.extend([f"[Baseline] {n}" for n in b_notes])
elif use_demo and Path("data/current.csv").exists():
    curr_df, c_notes = load_extreme_file("data/current.csv", "data/current.csv", max_rows=max_rows_cap)
    dataset_label = "data/current.csv (Built-in Demo)"
    io_warnings.extend(c_notes)
    if Path("data/baseline.csv").exists():
        base_df, b_notes = load_extreme_file("data/baseline.csv", "data/baseline.csv", max_rows=max_rows_cap)
        io_warnings.extend(b_notes)

for note in io_warnings:
    st.warning(note)

if curr_df is not None and not curr_df.empty:
    ref_df = base_df if (base_df is not None and not base_df.empty) else curr_df
    c_hash = fingerprint_dataframe(curr_df)
    b_hash = fingerprint_dataframe(base_df) if (base_df is not None and not base_df.empty) else "none"

    quality, anomalies, drift, schema, trust, pii_findings, masked_df, insights = cached_core_analysis(
        c_hash, b_hash, curr_df, base_df, contamination
    )

    high_drift_count = sum(1 for v in drift.values() if v.get("severity") == "HIGH")

    # Top Command Deck: Trust Score Banner + Live Embeddable Dataset Nutrition Label
    deck_left, deck_right = st.columns([2, 1])

    with deck_left:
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

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Rows", f"{quality['row_count']:,}")
        m2.metric("Completeness", f"{quality['completeness_score']}%")
        m3.metric("Anomalies", f"{anomalies['anomaly_count']} ({anomalies['anomaly_pct']}%)")
        m4.metric("High-Drift Cols", high_drift_count)

        st.markdown("#### Export Governance & Proof Artifacts")
        exp1, exp2, exp3 = st.columns(3)
        html_report = build_html_report(dataset_label, quality, drift, anomalies, insights)
        exp1.download_button(
            label="HTML Executive Report",
            data=html_report,
            file_name="data_quality_audit_report.html",
            mime="text/html",
        )
        lineage_cert = generate_lineage_certificate(dataset_label, curr_df, trust, quality, base_df)
        exp2.download_button(
            label="SHA-256 Lineage Cert",
            data=lineage_cert,
            file_name="data_lineage_certificate.json",
            mime="application/json",
        )
        if exp3.button("Log Run to Ledger"):
            log_profiler_run(dataset_label, quality, anomalies, trust)
            st.toast("Run snapshot recorded in telemetry_ledger.db!")

    with deck_right:
        nutrition_svg = generate_nutrition_label_svg(
            dataset_label, quality, trust, anomalies, high_drift_count, len(pii_findings)
        )
        st.markdown(nutrition_svg, unsafe_allow_html=True)
        st.download_button(
            label="Download Nutrition Label (.svg)",
            data=nutrition_svg,
            file_name="dataset_nutrition_label.svg",
            mime="image/svg+xml",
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

    # 13-Tab Enterprise Fleet & Autonomous Observability Suite
    (
        tab_overview,
        tab_fleet,
        tab_frontier,
        tab_causal_etl,
        tab_counterfactual,
        tab_forensics,
        tab_bias_synth,
        tab_ml,
        tab_sql,
        tab_privacy,
        tab_clean,
        tab_contract,
        tab_history_chaos,
    ) = st.tabs([
        "1. Drift & Anomalies",
        "2. Parallel Fleet & API",
        "3. Optimal Transport & Conformal",
        "4. Causal DAG, ETL & ZK",
        "5. Counterfactual Repair",
        "6. Benford & Graph",
        "7. Bias & Synthetic Twin",
        "8. ML Impact",
        "9. SQL Explorer",
        "10. PII Guard",
        "11. Auto-Cleaner",
        "12. Contracts & Pytest",
        "13. History & Chaos",
    ])

    with tab_overview:
        st.markdown("#### Column Quality & Missingness Profile")
        st.dataframe(pd.DataFrame(quality["columns"]).T, width="stretch")

        if base_df is not None and not base_df.empty:
            if schema and not schema["is_compatible"]:
                st.warning(f"Schema Mismatch Detected: {schema}")

            if drift:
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
                    base_counts = base_df[selected_col].value_counts(normalize=True).head(25).rename("Baseline")
                    curr_counts = curr_df[selected_col].value_counts(normalize=True).head(25).rename("Current")
                    st.bar_chart(pd.concat([base_counts, curr_counts], axis=1).fillna(0))

        st.markdown("#### Multivariate Anomalies (2D Scatter & Flagged Records)")
        scatter_res = build_anomaly_scatter_df(curr_df, anomalies.get("flagged_records", []))
        if scatter_res is not None:
            plot_df, x_col, y_col = scatter_res
            st.scatter_chart(plot_df.head(5000), x=x_col, y=y_col, color="Status")

        if anomalies["flagged_records"]:
            st.dataframe(pd.DataFrame(anomalies["flagged_records"]), width="stretch")

        st.markdown("#### Plain-English Root-Cause Diagnostics")
        for item in insights:
            st.markdown(f"- {item}")

    with tab_fleet:
        st.markdown("#### Multi-File Parallel Fleet Profiler (ThreadPoolExecutor)")
        st.caption("Upload 2 to 50+ datasets simultaneously to audit your entire company data lake in parallel across CPU workers.")
        batch_files = st.file_uploader(
            "Select Multiple Datasets to Profile Concurrently:",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
        )
        if batch_files:
            with st.spinner(f"Profiling {len(batch_files)} dataset(s) across parallel workers..."):
                fleet_df = run_parallel_batch_profile(batch_files, base_df=base_df, contamination=contamination)
            st.success(f"Completed parallel fleet audit of {len(fleet_df)} dataset(s)!")
            st.dataframe(fleet_df, width="stretch")

        st.divider()
        st.markdown("#### Company REST API & Docker Deployment Commands")
        st.caption("Integrate automated profiling directly into Airflow, Spark, Kafka, or CI/CD pipelines using the included FastAPI server:")
        st.code(
            "# Run multi-worker production REST API (4 concurrent workers)\n"
            "uvicorn api_server:app --host 0.0.0.0 --port 8000 --workers 4\n\n"
            "# Or deploy via Docker\n"
            "docker build -t data-quality-profiler .\n"
            "docker run -p 8501:8501 data-quality-profiler",
            language="bash",
        )

    with tab_frontier:
        st.markdown("#### Entropic Sinkhorn-Knopp Optimal Transport (Multivariate Wasserstein Drift)")
        if base_df is not None and not base_df.empty:
            ot_res = compute_sinkhorn_wasserstein(base_df, curr_df)
            ot1, ot2 = st.columns(2)
            ot1.metric("Sinkhorn Wasserstein-2 Distance", ot_res["wasserstein_cost"])
            ot2.metric("Geometric Manifold Verdict", ot_res["verdict"])
        else:
            st.info("Enable built-in demo dataset or upload a baseline dataset to compute Optimal Transport distance.")

        st.divider()
        st.markdown("#### Distribution-Free Split Conformal Prediction Calibrator")
        alpha_val = st.slider("Conformal Significance Level (Alpha — e.g. 0.05 = 95% Coverage Guarantee)", 0.01, 0.20, 0.05, 0.01)
        if base_df is not None and not base_df.empty:
            conf_summary, conf_df = run_conformal_calibration(base_df, curr_df, alpha=alpha_val)
            if conf_summary:
                cc1, cc2, cc3, cc4 = st.columns(4)
                cc1.metric("Guaranteed Coverage", f"{conf_summary['target_coverage_pct']}%")
                cc2.metric("Calibration Holdout", conf_summary["calibration_samples"])
                cc3.metric("Conformal Threshold", conf_summary["conformal_threshold"])
                cc4.metric("Conformal Rejection Rate", f"{conf_summary['empirical_rejection_pct']}%")
                st.dataframe(conf_df, width="stretch")
            else:
                st.info("Insufficient numeric columns or rows for conformal calibration.")

        st.divider()
        st.markdown("#### Topological Data Analysis (TDA) — Vietoris-Rips Betti Numbers")
        tda_res = compute_topological_betti_numbers(curr_df)
        tc1, tc2, tc3, tc4 = st.columns(4)
        tc1.metric("Betti-0 (Clusters)", tda_res["betti_0"])
        tc2.metric("Betti-1 (Manifold Holes)", tda_res["betti_1"])
        tc3.metric("Euler Characteristic", tda_res["euler_characteristic"])
        tc4.metric("Manifold Status", tda_res["topology_status"])

    with tab_causal_etl:
        st.markdown("#### Directed Causal DAG Discovery (Partial-Correlation Inference)")
        causal_edges, mermaid_dag = discover_causal_dag(ref_df)
        if causal_edges:
            st.dataframe(pd.DataFrame(causal_edges), width="stretch")
            if mermaid_dag:
                st.graphviz_chart(
                    "digraph { rankdir=LR; "
                    + " ".join(f'"{e["causal_driver"]}" -> "{e["downstream_effect"]}" [label="{e["direct_strength"]:+.2f}"];' for e in causal_edges)
                    + " }"
                )
        else:
            st.info("No strong direct causal edges detected above threshold.")

        st.divider()
        st.markdown("#### Autonomous Python ETL Pipeline Code Generator (`clean_pipeline.py`)")
        etl_code = synthesize_etl_script(ref_df)
        with st.expander("Preview Auto-Generated `clean_pipeline.py`"):
            st.code(etl_code, language="python")
        st.download_button(
            label="Download Production ETL Script (clean_pipeline.py)",
            data=etl_code,
            file_name="clean_pipeline.py",
            mime="text/x-python",
        )

        st.divider()
        st.markdown("#### Zero-Knowledge Schema & SLA Proof Verifier")
        zk_sla = st.slider("Max Allowed Missingness SLA (%)", 0.0, 25.0, 5.0, 0.5)
        zk_c1, zk_c2 = st.columns(2)
        with zk_c1:
            proof_obj = generate_zk_commitment(curr_df, max_null_pct=zk_sla)
            proof_str = json.dumps(proof_obj, indent=2)
            st.code(proof_str, language="json")
            st.download_button(
                label="Download ZK Commitment Proof (.json)",
                data=proof_str,
                file_name="zk_sla_proof.json",
                mime="application/json",
            )
        with zk_c2:
            pasted_proof = st.text_area("Paste ZK Commitment JSON to Verify Against Current Data:", value=proof_str, height=180)
            if st.button("Verify Zero-Knowledge Proof"):
                ok, msg = verify_zk_commitment(curr_df, pasted_proof)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    with tab_counterfactual:
        st.markdown("#### Counterfactual Minimal-Change Anomaly Flipper")
        cf_rows = explain_counterfactuals(curr_df, anomalies.get("flagged_records", []), contamination=contamination)
        if cf_rows:
            st.success(f"Computed minimal counterfactual repair paths for {len(cf_rows)} anomalous record(s):")
            st.dataframe(pd.DataFrame(cf_rows), width="stretch")
        else:
            st.info("No single-feature counterfactual repairs needed or insufficient numeric columns.")

    with tab_forensics:
        st.markdown("#### Benford's Law First-Digit Integrity Audit")
        benford_summary, benford_charts = run_benford_forensics(curr_df)
        if benford_summary:
            st.dataframe(pd.DataFrame(benford_summary), width="stretch")
            chosen_b_col = st.selectbox("Inspect First-Digit Frequency Curve:", list(benford_charts.keys()))
            st.bar_chart(benford_charts[chosen_b_col])
        else:
            st.info("No multi-order numeric columns with >= 50 rows eligible for Benford's Law analysis.")

        st.divider()
        st.markdown("#### Correlation-Graph Structural Fracture & Shannon Information Entropy")
        if base_df is not None and not base_df.empty:
            graph_res = detect_correlation_fractures(base_df, curr_df)
            st.metric("Frobenius Correlation Fracture Score", graph_res["frobenius_fracture"])
            if graph_res["fractured_pairs"]:
                st.dataframe(pd.DataFrame(graph_res["fractured_pairs"]), width="stretch")
            else:
                st.success("All pairwise feature correlations remain structurally intact.")

        entropy_rows = profile_information_entropy(curr_df)
        if entropy_rows:
            st.dataframe(pd.DataFrame(entropy_rows), width="stretch")

    with tab_bias_synth:
        st.markdown("#### Ethical AI — Algorithmic Fairness & Disparate Impact (80%-Rule) Auditor")
        bias_rows = audit_demographic_bias(curr_df)
        if bias_rows:
            st.dataframe(pd.DataFrame(bias_rows), width="stretch")
        else:
            st.info("No categorical segment columns with 2–15 unique groups found for fairness evaluation.")

        st.divider()
        st.markdown("#### Differential-Privacy Synthetic Twin Generator")
        sc1, sc2 = st.columns(2)
        synth_rows = sc1.slider("Synthetic Rows to Generate", 100, 2000, 500, 100)
        epsilon = sc2.slider("Privacy Budget (Epsilon — lower = stronger privacy)", 0.1, 5.0, 1.0, 0.1)

        if st.button("Generate Differentially Private Synthetic Twin"):
            twin_df = generate_synthetic_twin(curr_df, n_rows=synth_rows, epsilon=epsilon)
            st.success(f"Synthesized {len(twin_df)} differentially private records (epsilon={epsilon})!")
            st.dataframe(twin_df.head(10), width="stretch")
            st.download_button(
                label="Download Synthetic Twin (synthetic_twin.csv)",
                data=twin_df.to_csv(index=False).encode("utf-8"),
                file_name="synthetic_twin.csv",
                mime="text/csv",
            )

    with tab_ml:
        st.markdown("#### Downstream ML Model Degradation Simulator")
        if base_df is not None and not base_df.empty:
            ml_res = simulate_downstream_ml_impact(base_df, curr_df)
            if ml_res:
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric(f"Baseline {ml_res['metric_name']}", f"{ml_res['baseline_score']}%")
                mc2.metric(f"Current {ml_res['metric_name']}", f"{ml_res['current_score']}%")
                mc3.metric("Performance Degradation", f"{ml_res['degradation_pct']}%", delta=f"{-ml_res['degradation_pct']}%")
                st.info(f"Surrogate model predicting `{ml_res['target_column']}` from `{', '.join(ml_res['features_used'])}`.")
            else:
                st.warning("Insufficient shared numeric features or rows to run downstream ML simulation.")
        else:
            st.info("Enable the built-in demo dataset or upload a baseline dataset to simulate downstream ML degradation.")

    with tab_sql:
        st.markdown("#### In-Browser SQL Slice & Anomaly Explorer")
        default_sql = "SELECT * FROM current_data LIMIT 15;"
        sql_query = st.text_area("SQL Query (`current_data`, `baseline_data`):", value=default_sql, height=100)
        if st.button("Execute SQL Query"):
            res_df, err = run_sql_on_dataframes(sql_query, curr_df, base_df)
            if err:
                st.error(err)
            elif res_df is not None:
                st.success(f"Returned {len(res_df)} row(s):")
                st.dataframe(res_df, width="stretch")

    with tab_privacy:
        st.markdown("#### Autonomous PII Scanner & Cryptographic Anonymizer")
        if pii_findings:
            st.warning(f"Detected {len(pii_findings)} sensitive column(s) requiring anonymization:")
            st.dataframe(pd.DataFrame(pii_findings), width="stretch")
        else:
            st.success("Zero high-risk PII columns detected in current dataset.")

        st.download_button(
            label="Download SHA-256 Masked / Anonymized CSV",
            data=masked_df.to_csv(index=False).encode("utf-8"),
            file_name="anonymized_dataset.csv",
            mime="text/csv",
        )

    with tab_clean:
        st.markdown("#### Self-Healing Auto-Remediation Pipeline")
        c_dup = st.checkbox("Drop Exact Duplicate Rows", value=True)
        c_imp = st.checkbox("Impute Missing Values (Median / Mode)", value=True)
        c_cap = st.checkbox("Cap Extreme Outliers (3x IQR Winsorization)", value=True)

        if st.button("Run Auto-Remediation Now"):
            cleaned_df, audit_log = auto_remediate(curr_df, drop_duplicates=c_dup, impute_missing=c_imp, cap_outliers=c_cap)
            cleaned_quality = run_quality_checks(cleaned_df)
            try:
                cleaned_anomalies = detect_anomalies(cleaned_df, contamination=contamination)
            except Exception:
                cleaned_anomalies = {"anomaly_count": 0, "anomaly_pct": 0.0, "flagged_records": []}
            cleaned_trust = compute_trust_score(cleaned_quality, {}, cleaned_anomalies)

            st.success(f"Applied {len(audit_log)} repair action(s)! Trust Score jumped: {trust['score']} -> {cleaned_trust['score']} / 100")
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
            st.code(pytest_code, language="python")
            st.download_button(
                label="Download test_data_quality.py",
                data=pytest_code,
                file_name="test_data_quality.py",
                mime="text/x-python",
            )

    with tab_history_chaos:
        st.markdown("#### Time-Travel Telemetry Ledger & Trust Trajectory")
        if st.button("Seed 7-Day Demo Trajectory"):
            seed_7day_history(dataset_label, trust["score"])
            st.success("Seeded 7-day historical batch trajectory!")

        hist_df = load_run_history()
        if not hist_df.empty:
            st.line_chart(hist_df.set_index("run_timestamp")[["trust_score", "completeness_score"]])
            st.dataframe(hist_df, width="stretch")
        else:
            st.info("Click 'Seed 7-Day Demo Trajectory' or 'Log Run to Ledger' above to populate history.")

        st.divider()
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
    st.info("Enable 'Load Built-in Demo Dataset' in the sidebar or upload any CSV, Excel, Parquet, or JSON file above.")