# Automated Data Quality & Anomaly Profiler

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://datapulse-quality-profiler.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20Microservice-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live Interactive Dashboard:** [https://datapulse-quality-profiler.streamlit.app](https://datapulse-quality-profiler.streamlit.app)  
**Author:** Vishal Singh (B.Tech CSE - AI, ID: Gf202346545)

An end-to-end **data observability, geometric drift detection, and self-healing quality platform** built in Python. Unifies schema contracts, statistical & optimal-transport drift, conformal uncertainty quantification, forensic auditing, differential-privacy synthetic twins, and autonomous code generation.

---

## System Architecture

```mermaid
flowchart LR
    A[Raw Files: CSV / Excel / Parquet / JSON] --> B[safe_io.py: Encoding Sniffer & Reservoir Sampler]
    B --> C{Core & Frontier Engines}
    C --> D[Quality, PSI/KS/JS Drift & Isolation Forest]
    C --> E[Sinkhorn Optimal Transport & Conformal UQ]
    C --> F[Topological Betti TDA & Causal DAG]
    C --> G[Benford Forensics, PII Guard & DP Twin]
    D & E & F & G --> H[0-100 Data Trust Score & SVG Nutrition Label]
    H --> I[13-Tab Streamlit UI]
    H --> J[4-Worker FastAPI REST + Docker]
    H --> K[Self-Healing Auto-Cleaner & Pytest/ETL Codegen]
```

---

## Empirical Performance Benchmarks

| Dataset Scale | Quality + Drift | Isolation Forest | Sinkhorn OT + Conformal + TDA | Peak RAM | Trust Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1,000 rows | 0.028s | 1.191s | 0.809s | 5.3 MB | 82.0/100 |
| 10,000 rows | 0.068s | 1.288s | 1.054s | 4.5 MB | 82.0/100 |
| 50,000 rows | 0.087s | 2.250s | 3.137s | 11.8 MB | 82.0/100 |

---

## Core Capabilities

- **Multi-Format & Out-of-Core Ingestion (`safe_io.py`, `chunked_profiler.py`):** Handles CSV, TSV, Excel, Parquet, and JSON with automatic encoding/delimiter recovery, reservoir sampling, and streaming Welford variance calculation.
- **Frontier Drift & Uncertainty (`optimal_transport.py`, `conformal_engine.py`, `topology_audit.py`):** Entropic Sinkhorn-Knopp Wasserstein-2 multivariate drift, Split Conformal Prediction p-values, and Vietoris-Rips Betti numbers.
- **Causal & Counterfactual Diagnostics (`causal_discovery.py`, `counterfactuals.py`, `copilot.py`):** Partial-correlation directed causal DAGs, minimal-change counterfactual outlier flippers, and a natural-language Observability Copilot.
- **Forensics, Privacy & Cryptographic Proof (`forensics.py`, `bias_auditor.py`, `privacy_guard.py`, `synth_twin.py`, `zk_proof.py`):** Benford's Law first-digit checks, EEOC 80%-rule fairness audits, SHA-256 PII anonymization, Laplace differential-privacy synthetic twins, and Zero-Knowledge SLA commitments.
- **Self-Healing & CI/CD Codegen (`remediator.py`, `etl_codegen.py`, `contracts.py`, `test_synth.py`):** Automated deduplication, imputation, IQR winsorization, and auto-generated `clean_pipeline.py` and `test_data_quality.py` suites.

---

## Quickstart

```bash
git clone https://github.com/vishalthakur05/data-quality-profiler.git
cd data-quality-profiler
pip install -r requirements.txt

# Launch 13-Tab Observability Dashboard
streamlit run app.py

# Launch 4-Worker Production REST API
uvicorn api_server:app --host 0.0.0.0 --port 8000 --workers 4
```