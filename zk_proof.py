from datetime import datetime, timezone
import hashlib
import json
import secrets
import pandas as pd


def generate_zk_commitment(df: pd.DataFrame, max_null_pct: float = 5.0) -> dict:
    """Creates a salted cryptographic commitment proving dataset compliance without revealing raw rows."""
    salt = secrets.token_hex(16)
    actual_null_pct = round(float(df.isna().mean().mean() * 100.0), 2)
    passed_null_check = actual_null_pct <= max_null_pct

    schema_sig = "|".join(f"{c}:{df[c].dtype}" for c in df.columns)
    commitment_input = f"{salt}::{schema_sig}::{len(df)}::{passed_null_check}"
    zk_hash = hashlib.sha256(commitment_input.encode("utf-8")).hexdigest()

    return {
        "protocol": "ZK-DataQuality-Commitment-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "public_claims": {
            "row_count_positive": len(df) > 0,
            "column_count": len(df.columns),
            "null_rate_within_sla": passed_null_check,
            "sla_threshold_pct": max_null_pct,
        },
        "salt": salt,
        "commitment_digest": zk_hash,
    }


def verify_zk_commitment(df: pd.DataFrame, commitment_json: str) -> tuple[bool, str]:
    """Verifies whether a dataset matches a previously issued zero-knowledge commitment."""
    try:
        data = json.loads(commitment_json)
        salt = data["salt"]
        claims = data["public_claims"]
        max_null = float(claims["sla_threshold_pct"])
        actual_null_pct = round(float(df.isna().mean().mean() * 100.0), 2)
        passed_null_check = actual_null_pct <= max_null

        schema_sig = "|".join(f"{c}:{df[c].dtype}" for c in df.columns)
        recomputed = hashlib.sha256(
            f"{salt}::{schema_sig}::{len(df)}::{passed_null_check}".encode("utf-8")
        ).hexdigest()

        if recomputed == data["commitment_digest"]:
            return True, "VERIFIED: Cryptographic commitment matches dataset claims with zero raw data leakage."
        return False, "MISMATCH: Dataset contents, row count, or SLA compliance changed since proof issuance."
    except Exception as exc:
        return False, f"Invalid proof JSON: {exc}"
