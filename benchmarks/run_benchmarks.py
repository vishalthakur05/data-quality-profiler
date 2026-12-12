import time
import tracemalloc
import numpy as np
import pandas as pd

from src.quality_checks import run_quality_checks
from src.drift_detector import detect_drift
from src.anomaly_detector import detect_anomalies
from optimal_transport import compute_sinkhorn_wasserstein
from conformal_engine import run_conformal_calibration
from topology_audit import compute_topological_betti_numbers
from trust_score import compute_trust_score


def make_synthetic_benchmark_data(n_rows: int, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = pd.DataFrame({
        "age": rng.integers(21, 68, size=n_rows),
        "income": rng.normal(62000, 14000, size=n_rows).round(2),
        "credit_score": rng.normal(710, 55, size=n_rows).round(0),
        "txn_count": rng.poisson(18, size=n_rows),
        "region": rng.choice(["North", "South", "East", "West"], size=n_rows),
    })
    curr = base.copy()
    curr["income"] = (curr["income"] * 1.18 + 4500).round(2)
    curr.loc[rng.choice(n_rows, size=max(1, n_rows // 50), replace=False), "income"] *= 4.5
    return base, curr


def run_suite():
    print("| Dataset Scale | Quality + Drift (s) | Isolation Forest (s) | Sinkhorn OT + Conformal + TDA (s) | Peak RAM (MB) | Trust Score |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for n in [1_000, 10_000, 50_000]:
        base_df, curr_df = make_synthetic_benchmark_data(n)
        tracemalloc.start()

        t0 = time.perf_counter()
        q = run_quality_checks(curr_df)
        d = detect_drift(base_df, curr_df)
        t1 = time.perf_counter()

        a = detect_anomalies(curr_df, contamination=0.03)
        t2 = time.perf_counter()

        _ = compute_sinkhorn_wasserstein(base_df, curr_df)
        _ = run_conformal_calibration(base_df, curr_df, alpha=0.05)
        _ = compute_topological_betti_numbers(curr_df)
        t3 = time.perf_counter()

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        trust = compute_trust_score(q, d, a)
        print(
            f"| {n:,} rows | {t1 - t0:.3f}s | {t2 - t1:.3f}s | {t3 - t2:.3f}s | "
            f"{peak_bytes / (1024 * 1024):.1f} MB | {trust['score']}/100 |"
        )


if __name__ == "__main__":
    run_suite()
