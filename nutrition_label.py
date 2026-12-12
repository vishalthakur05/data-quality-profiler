import html


def generate_nutrition_label_svg(
    dataset_name: str,
    quality: dict,
    trust: dict,
    anomalies: dict,
    high_drift_cols: int,
    pii_count: int,
) -> str:
    """Generates an FDA-style Dataset Nutrition Label SVG card for READMEs and papers."""
    safe_name = html.escape(dataset_name[:34])
    score = trust.get("score", 0.0)
    color = trust.get("color", "#10b981")
    rows = quality.get("row_count", 0)
    cols = len(quality.get("columns", {}))
    comp = quality.get("completeness_score", 0.0)
    dups = quality.get("duplicate_rows", 0)
    anom_pct = anomalies.get("anomaly_pct", 0.0)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="380" height="470" viewBox="0 0 380 470">
  <rect x="6" y="6" width="368" height="458" rx="12" fill="#ffffff" stroke="#111827" stroke-width="4"/>
  <text x="22" y="44" font-family="Arial, Helvetica, sans-serif" font-size="28" font-weight="900" fill="#111827">Dataset Facts</text>
  <text x="22" y="66" font-family="Arial, Helvetica, sans-serif" font-size="13" fill="#4b5563">{safe_name}</text>
  <line x1="20" y1="78" x2="360" y2="78" stroke="#111827" stroke-width="8"/>

  <text x="22" y="102" font-family="Arial, Helvetica, sans-serif" font-size="13" font-weight="700" fill="#111827">Batch Size: {rows:,} rows × {cols} features</text>
  <line x1="20" y1="114" x2="360" y2="114" stroke="#111827" stroke-width="4"/>

  <text x="22" y="136" font-family="Arial, Helvetica, sans-serif" font-size="12" font-weight="700" fill="#374151">COMPOSITE DATA TRUST SCORE</text>
  <text x="22" y="174" font-family="Arial, Helvetica, sans-serif" font-size="38" font-weight="900" fill="{color}">{score} / 100</text>
  <line x1="20" y1="188" x2="360" y2="188" stroke="#111827" stroke-width="6"/>

  <text x="22" y="214" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="700" fill="#111827">Completeness</text>
  <text x="358" y="214" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="800" fill="#111827">{comp}%</text>
  <line x1="20" y1="224" x2="360" y2="224" stroke="#d1d5db" stroke-width="1.5"/>

  <text x="22" y="250" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="700" fill="#111827">Duplicate Rows</text>
  <text x="358" y="250" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="800" fill="#111827">{dups}</text>
  <line x1="20" y1="260" x2="360" y2="260" stroke="#d1d5db" stroke-width="1.5"/>

  <text x="22" y="286" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="700" fill="#111827">High-Drift Columns (PSI/JS)</text>
  <text x="358" y="286" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="800" fill="#111827">{high_drift_cols}</text>
  <line x1="20" y1="296" x2="360" y2="296" stroke="#d1d5db" stroke-width="1.5"/>

  <text x="22" y="322" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="700" fill="#111827">Multivariate Outlier Rate</text>
  <text x="358" y="322" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="800" fill="#111827">{anom_pct}%</text>
  <line x1="20" y1="332" x2="360" y2="332" stroke="#d1d5db" stroke-width="1.5"/>

  <text x="22" y="358" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="700" fill="#111827">Exposed PII Columns</text>
  <text x="358" y="358" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="800" fill="#111827">{pii_count}</text>
  <line x1="20" y1="372" x2="360" y2="372" stroke="#111827" stroke-width="6"/>

  <text x="22" y="398" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="#4b5563">* Evaluated via PSI, KS-Test, Isolation Forest &amp; Benford Audit.</text>
  <text x="22" y="418" font-family="Arial, Helvetica, sans-serif" font-size="11" font-weight="700" fill="#111827">Certified by Automated Data Quality &amp; Anomaly Profiler</text>
  <text x="22" y="436" font-family="Arial, Helvetica, sans-serif" font-size="10" fill="#6b7280">github.com/vishalthakur05/data-quality-profiler</text>
</svg>"""
