from datetime import datetime, timezone
import hashlib
import json
import pandas as pd


def compute_df_sha256(df: pd.DataFrame) -> str:
    """Computes a deterministic SHA-256 fingerprint of a DataFrame's schema and contents."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def generate_lineage_certificate(
    dataset_name: str,
    curr_df: pd.DataFrame,
    trust: dict,
    quality: dict,
    base_df: pd.DataFrame | None = None,
) -> str:
    """Builds a tamper-evident JSON cryptographic lineage certificate."""
    curr_hash = compute_df_sha256(curr_df)
    base_hash = compute_df_sha256(base_df) if base_df is not None else None

    seal_payload = f"{dataset_name}|{curr_hash}|{base_hash}|{trust['score']}"
    certificate_id = hashlib.sha256(seal_payload.encode("utf-8")).hexdigest()[:24].upper()

    cert = {
        "certificate_id": f"DQP-{certificate_id}",
        "issued_at_utc": datetime.now(timezone.utc).isoformat(),
        "profiler_author": "Vishal Singh (B.Tech CSE - AI, ID: Gf202346545)",
        "dataset_name": dataset_name,
        "current_dataset_sha256": curr_hash,
        "baseline_dataset_sha256": base_hash,
        "row_count": quality.get("row_count", len(curr_df)),
        "completeness_score": quality.get("completeness_score", 0.0),
        "composite_trust_score": trust.get("score", 0.0),
        "governance_verdict": trust.get("status", "UNKNOWN"),
    }
    return json.dumps(cert, indent=4)
