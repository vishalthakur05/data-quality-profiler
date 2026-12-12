from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
import pandas as pd

from src.quality_checks import run_quality_checks
from src.drift_detector import detect_drift
from src.anomaly_detector import detect_anomalies
from trust_score import compute_trust_score
from safe_io import load_extreme_file


def fingerprint_dataframe(df: pd.DataFrame) -> str:
    """Fast deterministic hash based on shape, columns, and sampled row hashes."""
    sample = df.head(500) if len(df) > 500 else df
    row_hashes = pd.util.hash_pandas_object(sample, index=False).values.tobytes()
    meta = f"{df.shape}|{list(df.columns)}|{list(df.dtypes)}".encode("utf-8")
    return hashlib.sha256(meta + row_hashes).hexdigest()


def _profile_single_item(
    name: str,
    raw_bytes: bytes,
    base_df: pd.DataFrame | None,
    contamination: float,
    max_rows: int,
) -> dict:
    """Worker task for profiling a single dataset inside a parallel thread pool."""
    class _MemBuf:
        def __init__(self, b: bytes):
            self._b = b
        def getvalue(self) -> bytes:
            return self._b

    df, warnings = load_extreme_file(_MemBuf(raw_bytes), filename=name, max_rows=max_rows)
    if df.empty:
        return {
            "dataset": name,
            "rows": 0,
            "completeness_pct": 0.0,
            "anomalies": 0,
            "high_drift_cols": 0,
            "trust_score": 0.0,
            "status": "FAILED TO PARSE",
        }

    quality = run_quality_checks(df)
    try:
        anomalies = detect_anomalies(df, contamination=contamination)
    except Exception:
        anomalies = {"anomaly_count": 0, "anomaly_pct": 0.0, "flagged_records": []}

    try:
        drift = detect_drift(base_df, df) if (base_df is not None and not base_df.empty) else {}
    except Exception:
        drift = {}

    trust = compute_trust_score(quality, drift, anomalies)
    high_drift = sum(1 for v in drift.values() if v.get("severity") == "HIGH")

    return {
        "dataset": name,
        "rows": quality["row_count"],
        "completeness_pct": quality["completeness_score"],
        "anomalies": anomalies["anomaly_count"],
        "high_drift_cols": high_drift,
        "trust_score": trust["score"],
        "status": trust["status"],
    }


def run_parallel_batch_profile(
    uploaded_files: list,
    base_df: pd.DataFrame | None = None,
    contamination: float = 0.03,
    max_rows: int = 25_000,
) -> pd.DataFrame:
    """Profiles multiple uploaded files concurrently across available CPU workers."""
    workers = min(8, max(2, (os.cpu_count() or 2)))
    payloads = [(f.name, f.getvalue()) for f in uploaded_files]
    results = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_profile_single_item, name, data, base_df, contamination, max_rows)
            for name, data in payloads
        ]
        for fut in as_completed(futures):
            results.append(fut.result())

    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values("trust_score", ascending=True).reset_index(drop=True)
