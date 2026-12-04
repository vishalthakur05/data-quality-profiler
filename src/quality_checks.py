import pandas as pd


def run_quality_checks(df: pd.DataFrame) -> dict:
    total_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    column_metrics = {}
    total_cells = total_rows * len(df.columns) if len(df.columns) > 0 else 1
    total_missing_cells = 0

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        total_missing_cells += missing_count
        missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows else 0.0
        unique_count = int(series.nunique(dropna=True))

        col_info = {
            "dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "is_constant": unique_count <= 1,
        }

        if pd.api.types.is_numeric_dtype(series) and unique_count > 0:
            col_info.update({
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std()), 4),
                "min": round(float(series.min()), 4),
                "median": round(float(series.median()), 4),
                "max": round(float(series.max()), 4),
            })

        column_metrics[col] = col_info

    completeness_score = round(100.0 * (1.0 - (total_missing_cells / total_cells)), 2)

    return {
        "row_count": total_rows,
        "column_count": len(df.columns),
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round((duplicate_rows / total_rows) * 100, 2) if total_rows else 0.0,
        "completeness_score": completeness_score,
        "columns": column_metrics,
    }
