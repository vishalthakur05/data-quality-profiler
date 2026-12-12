import numpy as np
import pandas as pd


def auto_remediate(df: pd.DataFrame, drop_duplicates: bool = True, impute_missing: bool = True, cap_outliers: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    """Cleans tabular data and returns (cleaned_df, audit_log)."""
    cleaned = df.copy()
    audit_log = []

    if drop_duplicates:
        dup_count = int(cleaned.duplicated().sum())
        if dup_count > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            audit_log.append({
                "column": "ALL",
                "action": "Drop Duplicate Rows",
                "affected_rows": dup_count,
                "detail": f"Removed {dup_count} exact duplicate row(s)",
            })

    if impute_missing:
        for col in cleaned.columns:
            null_count = int(cleaned[col].isna().sum())
            if null_count > 0:
                if pd.api.types.is_numeric_dtype(cleaned[col]):
                    fill_val = float(cleaned[col].median())
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    audit_log.append({
                        "column": col,
                        "action": "Median Imputation",
                        "affected_rows": null_count,
                        "detail": f"Filled {null_count} missing value(s) with median ({fill_val:.2f})",
                    })
                else:
                    mode_series = cleaned[col].mode()
                    fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "UNKNOWN"
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    audit_log.append({
                        "column": col,
                        "action": "Mode Imputation",
                        "affected_rows": null_count,
                        "detail": f"Filled {null_count} missing value(s) with mode ('{fill_val}')",
                    })

    if cap_outliers:
        numeric_cols = cleaned.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            q1 = cleaned[col].quantile(0.25)
            q3 = cleaned[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - 3.0 * iqr
                upper = q3 + 3.0 * iqr
                outlier_mask = (cleaned[col] < lower) | (cleaned[col] > upper)
                count = int(outlier_mask.sum())
                if count > 0:
                    cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)
                    audit_log.append({
                        "column": col,
                        "action": "IQR Outlier Capping (Winsorization)",
                        "affected_rows": count,
                        "detail": f"Clamped {count} extreme value(s) to [{lower:.2f}, {upper:.2f}]",
                    })

    return cleaned, audit_log
