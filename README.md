# Automated Data Quality & Anomaly Profiler

**Author:** Vishal Singh (B.Tech CSE - AI, ID: Gf202346545)  
**GitHub:** `vishalthakur05`

A modular Python utility for pre-ingestion data validation, statistical data drift monitoring (PSI, KS-Test, Jensen-Shannon Divergence), and multivariate anomaly detection with feature attribution (Isolation Forest + Z-Score).

## Quickstart in VS Code

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run CLI profiler with strict CI/CD gating
python main.py --baseline data/baseline.csv --current data/current.csv --output reports/audit_report.json --strict

# 4. Launch interactive Streamlit dashboard
streamlit run app.py
```

## Empirical Performance Benchmarks

| Dataset Scale | Quality + Drift | Isolation Forest | Sinkhorn OT + Conformal + TDA | Peak RAM | Trust Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1,000 rows | 0.028s | 1.191s | 0.809s | 5.3 MB | 82.0/100 |
| 10,000 rows | 0.068s | 1.288s | 1.054s | 4.5 MB | 82.0/100 |
| 50,000 rows | 0.087s | 2.250s | 3.137s | 11.8 MB | 82.0/100 |
