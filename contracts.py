import yaml
import pandas as pd


def generate_contract(df: pd.DataFrame, output_path: str = "data_contract.yaml") -> dict:
    """Learns a portable YAML data contract from a clean baseline DataFrame."""
    contract = {
        "dataset_info": {
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
        },
        "columns": {},
    }

    for col in df.columns:
        series = df[col]
        null_rate = float(series.isna().mean())
        col_spec = {
            "dtype": str(series.dtype),
            "max_null_rate": round(min(null_rate + 0.02, 1.0), 4),
        }

        if pd.api.types.is_numeric_dtype(series):
            clean_vals = series.dropna()
            if not clean_vals.empty:
                col_min = float(clean_vals.min())
                col_max = float(clean_vals.max())
                span = col_max - col_min
                col_spec["min"] = round(col_min - 0.1 * span, 4)
                col_spec["max"] = round(col_max + 0.1 * span, 4)
                col_spec["mean"] = round(float(clean_vals.mean()), 4)
        else:
            unique_vals = series.dropna().unique()
            if len(unique_vals) <= 20:
                col_spec["allowed_values"] = [str(v) for v in unique_vals]

        contract["columns"][col] = col_spec

    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(contract, f, sort_keys=False)

    return contract


def validate_contract(df: pd.DataFrame, contract_path: str = "data_contract.yaml") -> list[dict]:
    """Validates a target DataFrame against a saved YAML contract."""
    with open(contract_path, "r", encoding="utf-8") as f:
        contract = yaml.safe_load(f)

    violations = []
    expected_cols = contract.get("columns", {})

    for col, rules in expected_cols.items():
        if col not in df.columns:
            violations.append({"column": col, "rule": "missing_column", "detail": "Column missing from dataset"})
            continue

        series = df[col]
        actual_null_rate = float(series.isna().mean())
        if actual_null_rate > rules.get("max_null_rate", 1.0):
            violations.append({
                "column": col,
                "rule": "max_null_rate",
                "detail": f"Null rate {actual_null_rate:.1%} exceeds limit {rules['max_null_rate']:.1%}",
            })

        if "min" in rules and pd.api.types.is_numeric_dtype(series):
            below = int((series < rules["min"]).sum())
            if below > 0:
                violations.append({
                    "column": col,
                    "rule": "min_bound",
                    "detail": f"{below} rows below minimum bound {rules['min']}",
                })

        if "max" in rules and pd.api.types.is_numeric_dtype(series):
            above = int((series > rules["max"]).sum())
            if above > 0:
                violations.append({
                    "column": col,
                    "rule": "max_bound",
                    "detail": f"{above} rows above maximum bound {rules['max']}",
                })

        if "allowed_values" in rules:
            invalid = series.dropna()[~series.dropna().astype(str).isin(rules["allowed_values"])]
            if len(invalid) > 0:
                violations.append({
                    "column": col,
                    "rule": "allowed_values",
                    "detail": f"{len(invalid)} rows contain unexpected categories: {list(invalid.unique()[:3])}",
                })

    return violations
