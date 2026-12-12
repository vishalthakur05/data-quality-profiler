import numpy as np
import pandas as pd


def synthesize_etl_script(df: pd.DataFrame) -> str:
    """Generates a standalone, production-ready Python ETL cleaning script learned from df."""
    lines = [
        '"""Auto-Generated Production Data Remediation Pipeline"""',
        "import sys",
        "import pandas as pd",
        "",
        "",
        "def clean_batch(input_csv: str, output_csv: str) -> None:",
        "    df = pd.read_csv(input_csv)",
        "    df = df.drop_duplicates().reset_index(drop=True)",
        "",
    ]

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and not df[col].dropna().empty:
            med = round(float(df[col].median()), 4)
            q1 = float(df[col].quantile(0.25))
            q3 = float(df[col].quantile(0.75))
            iqr = q3 - q1
            lines.append(f"    # Remediate numeric column: {col}")
            lines.append(f"    if '{col}' in df.columns:")
            lines.append(f"        df['{col}'] = df['{col}'].fillna({med})")
            if iqr > 0:
                low = round(q1 - 3.0 * iqr, 4)
                high = round(q3 + 3.0 * iqr, 4)
                lines.append(f"        df['{col}'] = df['{col}'].clip(lower={low}, upper={high})")
            lines.append("")
        elif not df[col].dropna().empty:
            mode_val = str(df[col].mode().iloc[0]).replace("'", "\\'")
            lines.append(f"    # Remediate categorical column: {col}")
            lines.append(f"    if '{col}' in df.columns:")
            lines.append(f"        df['{col}'] = df['{col}'].fillna('{mode_val}')")
            lines.append("")

    lines.extend([
        "    df.to_csv(output_csv, index=False)",
        '    print(f"[OK] Saved {len(df)} cleaned rows to {output_csv}")',
        "",
        "",
        'if __name__ == "__main__":',
        '    in_path = sys.argv[1] if len(sys.argv) > 1 else "data/current.csv"',
        '    out_path = sys.argv[2] if len(sys.argv) > 2 else "cleaned_output.csv"',
        "    clean_batch(in_path, out_path)",
    ])
    return "\n".join(lines)
