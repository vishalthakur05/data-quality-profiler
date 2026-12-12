import math
import zlib
import pandas as pd


def profile_information_entropy(df: pd.DataFrame) -> list[dict]:
    """Computes Normalized Shannon Entropy and LZ77 Compression Ratio per column."""
    rows = []
    for col in df.columns:
        series = df[col].dropna().astype(str)
        if series.empty:
            continue

        counts = series.value_counts(normalize=True)
        entropy = -sum(p * math.log2(p) for p in counts if p > 0)
        max_entropy = math.log2(len(counts)) if len(counts) > 1 else 1.0
        norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

        raw_bytes = "\n".join(series.tolist()).encode("utf-8")
        comp_bytes = zlib.compress(raw_bytes, level=6)
        comp_ratio = len(raw_bytes) / max(1, len(comp_bytes))

        signal_note = (
            "Low Diversity / Repetitive Padding"
            if norm_entropy < 0.35 and len(series) > 20
            else "High Information Density"
        )

        rows.append({
            "column": col,
            "shannon_entropy_bits": round(entropy, 3),
            "normalized_entropy": round(norm_entropy, 3),
            "compression_ratio": round(comp_ratio, 2),
            "signal_diagnosis": signal_note,
        })

    return rows
