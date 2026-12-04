import argparse
import json
import sys
from pathlib import Path

from src.ingestion import load_dataset, validate_schema
from src.quality_checks import run_quality_checks
from src.drift_detector import detect_drift
from src.anomaly_detector import detect_anomalies


def main():
    parser = argparse.ArgumentParser(description="Automated Data Quality & Anomaly Profiler")
    parser.add_argument("--current", required=True, help="Path to target dataset (.csv, .parquet, .xlsx)")
    parser.add_argument("--baseline", required=False, help="Path to reference dataset for drift analysis")
    parser.add_argument("--output", default="reports/audit_report.json", help="Output JSON report path")
    parser.add_argument("--contamination", type=float, default=0.03, help="Expected outlier proportion (default: 0.03)")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if HIGH severity drift or schema mismatch occurs")
    args = parser.parse_args()

    curr_df = load_dataset(args.current)
    report = {
        "dataset": args.current,
        "schema_validation": {},
        "quality_summary": run_quality_checks(curr_df),
        "anomaly_summary": detect_anomalies(curr_df, contamination=args.contamination),
        "drift_summary": {},
    }

    if args.baseline:
        base_df = load_dataset(args.baseline)
        report["schema_validation"] = validate_schema(base_df, curr_df)
        report["drift_summary"] = detect_drift(base_df, curr_df)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(f"[OK] Audit report saved to {output_path}")
    print(
        f"Rows: {report['quality_summary']['row_count']} | "
        f"Completeness: {report['quality_summary']['completeness_score']}% | "
        f"Duplicates: {report['quality_summary']['duplicate_rows']} | "
        f"Anomalies: {report['anomaly_summary']['anomaly_count']}"
    )

    if args.strict:
        high_drift_cols = [
            col for col, info in report["drift_summary"].items()
            if info.get("severity") == "HIGH"
        ]
        schema_failed = report["schema_validation"] and not report["schema_validation"].get("is_compatible", True)
        if high_drift_cols or schema_failed:
            if schema_failed:
                print(f"[ALERT] Schema mismatch detected: {report['schema_validation']}")
            if high_drift_cols:
                print(f"[ALERT] High drift detected in columns: {', '.join(high_drift_cols)}")
            sys.exit(1)


if __name__ == "__main__":
    main()
