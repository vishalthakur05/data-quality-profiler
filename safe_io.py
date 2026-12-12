import csv
import io
from pathlib import Path
import numpy as np
import pandas as pd


MAX_SAFE_ROWS = 50_000


def _deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Renames duplicate or blank column headers cleanly."""
    seen = {}
    new_cols = []
    for idx, raw_col in enumerate(df.columns):
        col = str(raw_col).strip() if pd.notna(raw_col) and str(raw_col).strip() else f"unnamed_col_{idx}"
        if col in seen:
            seen[col] += 1
            new_cols.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            new_cols.append(col)
    df.columns = new_cols
    return df


def _sanitize_dataframe(df: pd.DataFrame, max_rows: int = MAX_SAFE_ROWS) -> tuple[pd.DataFrame, list[str]]:
    """Sanitizes extreme edge cases: infinities, unhashable cells, empty columns, and huge row counts."""
    warnings = []
    if df is None or df.empty or len(df.columns) == 0:
        return pd.DataFrame(), ["Dataset contains zero usable rows or columns."]

    df = _deduplicate_columns(df.copy())

    # Cap memory footprint on extreme row counts
    if len(df) > max_rows:
        orig_len = len(df)
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)
        warnings.append(f"Large file safeguard: sampled {max_rows:,} of {orig_len:,} rows for fast profiling.")

    # Replace +/-inf with NaN so statistical moments and Isolation Forest do not crash
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        inf_mask = np.isinf(df[num_cols].to_numpy(dtype=float, na_value=0.0))
        if inf_mask.any():
            df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
            warnings.append("Replaced infinite (+/-inf) numeric values with NaN.")

    # Convert unhashable dict/list objects (from JSON/Parquet) to strings
    for col in df.select_dtypes(include=["object"]).columns:
        sample_types = df[col].dropna().head(20).apply(type)
        if any(t in (dict, list, set, tuple) for t in sample_types):
            df[col] = df[col].apply(lambda x: str(x) if isinstance(x, (dict, list, set, tuple)) else x)
            warnings.append(f"Serialized nested objects in `{col}` to strings.")

    # Drop completely empty all-NaN columns if other valid columns exist
    all_null_cols = [c for c in df.columns if df[c].isna().all()]
    if all_null_cols and len(all_null_cols) < len(df.columns):
        df = df.drop(columns=all_null_cols)
        warnings.append(f"Ignored {len(all_null_cols)} 100%-empty column(s): {', '.join(all_null_cols[:5])}.")

    return df, warnings


def load_extreme_file(source, filename: str = "uploaded.csv", max_rows: int = MAX_SAFE_ROWS) -> tuple[pd.DataFrame, list[str]]:
    """Loads CSV, TSV, Excel, Parquet, or JSON safely across broken encodings, delimiters, and sizes."""
    ext = Path(filename).suffix.lower()
    raw_bytes = source.getvalue() if hasattr(source, "getvalue") else Path(filename).read_bytes()

    if not raw_bytes:
        return pd.DataFrame(), ["Uploaded file is 0 bytes (empty)."]

    df = None
    load_notes = []

    try:
        if ext in (".xlsx", ".xls"):
            df = pd.read_excel(io.BytesIO(raw_bytes), nrows=max_rows * 2)
        elif ext == ".parquet":
            df = pd.read_parquet(io.BytesIO(raw_bytes))
        elif ext == ".json":
            try:
                df = pd.read_json(io.BytesIO(raw_bytes))
            except ValueError:
                df = pd.read_json(io.BytesIO(raw_bytes), lines=True)
        else:
            # Multi-encoding + delimiter auto-sniffing for messy CSV/TSV/TXT files
            decoded_text = None
            for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
                try:
                    decoded_text = raw_bytes.decode(enc)
                    if enc != "utf-8":
                        load_notes.append(f"Auto-recovered non-UTF8 encoding (`{enc}`).")
                    break
                except UnicodeDecodeError:
                    continue

            if decoded_text is None:
                decoded_text = raw_bytes.decode("utf-8", errors="replace")
                load_notes.append("Decoded binary/corrupted characters using replacement mode.")

            # Sniff delimiter from first 4 KB
            sep = ","
            try:
                dialect = csv.Sniffer().sniff(decoded_text[:4096], delimiters=",;\t|")
                sep = dialect.delimiter
            except csv.Error:
                sep = "\t" if ext == ".tsv" else ","

            df = pd.read_csv(
                io.StringIO(decoded_text),
                sep=sep,
                on_bad_lines="skip",
                low_memory=False,
            )
    except Exception as exc:
        return pd.DataFrame(), [f"Could not parse `{filename}`: {exc}"]

    clean_df, sanitize_notes = _sanitize_dataframe(df, max_rows=max_rows)
    return clean_df, load_notes + sanitize_notes
