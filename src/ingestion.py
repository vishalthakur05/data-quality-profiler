from pathlib import Path
import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Supported: .csv, .parquet, .xlsx")

    if df.empty:
        raise ValueError(f"Loaded dataset '{path}' is empty.")

    return df


def validate_schema(baseline_df: pd.DataFrame, current_df: pd.DataFrame) -> dict:
    base_cols = set(baseline_df.columns)
    curr_cols = set(current_df.columns)

    missing_in_current = sorted(list(base_cols - curr_cols))
    extra_in_current = sorted(list(curr_cols - base_cols))
    shared_cols = [c for c in baseline_df.columns if c in curr_cols]

    dtype_mismatches = {}
    for col in shared_cols:
        base_dtype = str(baseline_df[col].dtype)
        curr_dtype = str(current_df[col].dtype)
        if base_dtype != curr_dtype:
            dtype_mismatches[col] = {"baseline": base_dtype, "current": curr_dtype}

    return {
        "is_compatible": len(missing_in_current) == 0 and len(dtype_mismatches) == 0,
        "missing_columns": missing_in_current,
        "extra_columns": extra_in_current,
        "dtype_mismatches": dtype_mismatches,
    }
