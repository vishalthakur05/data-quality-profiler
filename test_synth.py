import pandas as pd


def synthesize_pytest_code(df: pd.DataFrame, dataset_path: str = "data/current.csv") -> str:
    """Synthesizes a ready-to-run pytest validation script tailored to df."""
    lines = [
        "import pandas as pd",
        "import pytest",
        "",
        "",
        "@pytest.fixture",
        "def dataset():",
        f'    return pd.read_csv("{dataset_path}")',
        "",
        "",
        "def test_schema_and_non_empty(dataset):",
        "    assert len(dataset) > 0, 'Dataset must not be empty'",
        f"    expected_cols = {list(df.columns)}",
        "    for col in expected_cols:",
        "        assert col in dataset.columns, f'Missing expected column: {col}'",
        "",
    ]

    for col in df.columns:
        safe_name = "".join(ch if ch.isalnum() else "_" for ch in col).lower()
        null_limit = round(min(float(df[col].isna().mean()) + 0.02, 1.0), 4)
        lines.append(f"def test_column_{safe_name}_quality(dataset):")
        lines.append(f"    null_rate = dataset['{col}'].isna().mean()")
        lines.append(f"    assert null_rate <= {null_limit}, f'{col} null rate {{null_rate:.2%}} exceeded {null_limit:.2%}'")

        if pd.api.types.is_numeric_dtype(df[col]) and not df[col].dropna().empty:
            c_min = float(df[col].min())
            c_max = float(df[col].max())
            span = c_max - c_min
            low = round(c_min - 0.15 * span, 2)
            high = round(c_max + 0.15 * span, 2)
            lines.append(f"    valid = dataset['{col}'].dropna()")
            lines.append(f"    assert (valid >= {low}).all() and (valid <= {high}).all(), '{col} values out of learned bounds [{low}, {high}]'")
        lines.append("")

    return "\n".join(lines)
