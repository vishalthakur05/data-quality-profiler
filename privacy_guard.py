import hashlib
import re
import pandas as pd


PII_PATTERNS = {
    "Email Address": re.compile(r"^[\w\.-]+@[\w\.-]+\.\w{2,}$"),
    "Phone Number": re.compile(r"^(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$"),
    "IPv4 Address": re.compile(r"^\d{1,3}(\.\d{1,3}){3}$"),
    "Government / Tax ID": re.compile(r"^(\d{3}-\d{2}-\d{4}|\d{4}\s?\d{4}\s?\d{4}|[A-Z]{5}\d{4}[A-Z])$"),
}

SENSITIVE_COL_HINTS = ("email", "phone", "mobile", "ssn", "aadhaar", "pan", "name", "address", "card", "ip")


def scan_and_mask_pii(df: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    """Detects PII columns via regex + column name heuristics and returns a masked DataFrame."""
    findings = []
    masked_df = df.copy()

    for col in df.columns:
        col_lower = col.lower()
        sample = df[col].dropna().astype(str).head(200)
        if sample.empty:
            continue

        detected_type = None
        match_rate = 0.0

        for label, pattern in PII_PATTERNS.items():
            hits = sample.apply(lambda v: bool(pattern.match(v.strip()))).mean()
            if hits >= 0.25:
                detected_type = label
                match_rate = float(hits)
                break

        if not detected_type and any(hint in col_lower for hint in SENSITIVE_COL_HINTS):
            detected_type = "Sensitive Identifier (Header Match)"
            match_rate = 1.0

        if detected_type:
            findings.append({
                "column": col,
                "pii_category": detected_type,
                "confidence_pct": round(match_rate * 100, 1),
                "remediation": "SHA-256 Tokenized",
            })
            masked_df[col] = masked_df[col].apply(
                lambda v: f"TOK_{hashlib.sha256(str(v).encode('utf-8')).hexdigest()[:12]}"
                if pd.notna(v)
                else v
            )

    return findings, masked_df
