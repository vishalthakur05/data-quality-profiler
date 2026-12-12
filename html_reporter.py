from datetime import datetime
import html
import pandas as pd


def build_html_report(dataset_name: str, quality: dict, drift: dict, anomalies: dict, insights: list[str]) -> str:
    """Builds a self-contained HTML executive audit report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    insight_items = "".join(f"<li>{html.escape(line.replace('**', ''))}</li>" for line in insights)

    drift_rows_html = ""
    for col, info in drift.items():
        metric_str = (
            f"PSI: {info.get('psi', 0):.3f} | KS: {info.get('ks_statistic', 0):.3f}"
            if info.get("type") == "numerical"
            else f"JS Divergence: {info.get('js_divergence', 0):.3f}"
        )
        drift_rows_html += (
            f"<tr><td>{html.escape(col)}</td><td>{html.escape(info.get('type', ''))}</td>"
            f"<td><b>{html.escape(info.get('severity', 'LOW'))}</b></td><td>{metric_str}</td></tr>"
        )

    if not drift_rows_html:
        drift_rows_html = "<tr><td colspan='4'>No baseline provided for drift comparison.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Data Quality Audit Report - {html.escape(dataset_name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 40px; color: #1f2937; background: #f9fafb; }}
  .container {{ max-width: 960px; margin: auto; background: #fff; padding: 32px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.06); }}
  h1 {{ margin-top: 0; color: #111827; }}
  .meta {{ color: #6b7280; font-size: 14px; margin-bottom: 24px; }}
  .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 28px; }}
  .card {{ background: #f3f4f6; padding: 16px; border-radius: 8px; }}
  .card .label {{ font-size: 12px; color: #6b7280; text-transform: uppercase; }}
  .card .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; color: #111827; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; margin-bottom: 24px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #e5e7eb; font-size: 14px; }}
  th {{ background: #f3f4f6; }}
  ul {{ line-height: 1.7; }}
</style>
</head>
<body>
<div class="container">
  <h1>Automated Data Quality &amp; Anomaly Audit Report</h1>
  <div class="meta">Dataset: <b>{html.escape(dataset_name)}</b> | Generated: {timestamp}</div>
  <div class="cards">
    <div class="card"><div class="label">Total Rows</div><div class="val">{quality.get('row_count', 0)}</div></div>
    <div class="card"><div class="label">Completeness</div><div class="val">{quality.get('completeness_score', 0)}%</div></div>
    <div class="card"><div class="label">Duplicate Rows</div><div class="val">{quality.get('duplicate_rows', 0)}</div></div>
    <div class="card"><div class="label">Anomalies</div><div class="val">{anomalies.get('anomaly_count', 0)} ({anomalies.get('anomaly_pct', 0)}%)</div></div>
  </div>
  <h2>Plain-English Root-Cause Diagnostics</h2>
  <ul>{insight_items}</ul>
  <h2>Statistical Drift Summary</h2>
  <table>
    <thead><tr><th>Column</th><th>Type</th><th>Severity</th><th>Key Metrics</th></tr></thead>
    <tbody>{drift_rows_html}</tbody>
  </table>
</div>
</body>
</html>"""
