import numpy as np
import pandas as pd


def build_numeric_comparison_bins(base_series: pd.Series, curr_series: pd.Series, bins: int = 12) -> pd.DataFrame:
    """Computes aligned normalized histogram densities for Baseline vs. Current numeric series."""
    b_clean = base_series.dropna()
    c_clean = curr_series.dropna()
    if b_clean.empty or c_clean.empty:
        return pd.DataFrame()

    combined_min = min(float(b_clean.min()), float(c_clean.min()))
    combined_max = max(float(b_clean.max()), float(c_clean.max()))
    if combined_min == combined_max:
        return pd.DataFrame()

    edges = np.linspace(combined_min, combined_max, bins + 1)
    b_hist, _ = np.histogram(b_clean, bins=edges)
    c_hist, _ = np.histogram(c_clean, bins=edges)

    b_pct = (b_hist / max(1, len(b_clean))) * 100.0
    c_pct = (c_hist / max(1, len(c_clean))) * 100.0
    labels = [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(bins)]

    return pd.DataFrame({"Baseline (%)": b_pct, "Current (%)": c_pct}, index=labels)


def build_anomaly_scatter_df(curr_df: pd.DataFrame, flagged_records: list[dict]) -> tuple[pd.DataFrame, str, str] | None:
    """Prepares a 2D scatter DataFrame labeling Normal vs. Anomaly points across top 2 numeric features."""
    num_cols = curr_df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2:
        return None

    x_col, y_col = num_cols[0], num_cols[1]
    plot_df = curr_df[[x_col, y_col]].dropna().copy()
    plot_df["Status"] = "Normal"

    flagged_indices = set()
    for rec in flagged_records:
        idx = rec.get("row_index", rec.get("index"))
        if idx is not None and idx in plot_df.index:
            flagged_indices.add(idx)

    if flagged_indices:
        plot_df.loc[list(flagged_indices), "Status"] = "Anomaly"

    return plot_df, x_col, y_col
