import argparse
import json
import sys
from pathlib import Path

from src.ingestion import load_dataset, validate_schema
from src.quality_checks import run_quality_checks
from src.drift_detector import detect_drift
from src.anomaly_detector import detect_anomalies
from contracts import generate_contract, validate_contract
from explainer import explain_findings
from alerts import send_webhook_alert


def main():
    parser = argparse.ArgumentParser(description="Automated Data Quality & Anomaly Profiler")
    parser.add_argument("--current", required=False, help="Path to target dataset (.csv, .parquet, .xlsx)")
    parser.add_argument("--baseline", required=False, help="Path to reference dataset for drift/contract learning")
    parser.add_argument("--output", default="reports/audit_report.json", help="Output JSON report path")
    parser.add_argument("--contamination", type=float, default=0.03, help="Expected outlier proportion (default: 0.03)")
    parser.add_argument("--learn", action="store_true", help="Auto-generate data_contract.yaml from --baseline")
    parser.add_argument("--contract", default=None, help="Path to YAML data contract to validate against")
    parser.add_argument("--webhook", default=None, help="Slack or Discord incoming webhook URL for alerts")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 on HIGH drift, schema, or contract failure")
    args = parser.parse_args()

    # Mode 1: Auto-learn YAML data contract from baseline dataset
    if args.learn:
        if not args.baseline:
            print("[ERROR] --baseline is required when using --learn")
            sys.exit(1)
        base_df = load_dataset(args.baseline)
        contract_path = args.contract or "data_contract.yaml"
        generate_contract(base_df, contract_path)
        print(f"[OK] Learned YAML data contract saved to {contract_path}")
        return

    if not args.current:
        print("[ERROR] --current is required unless running with --learn")
        sys.exit(1)

    curr_df = load_dataset(args.current)
    base_df = load_dataset(args.baseline) if args.baseline else curr_df

    report = {
        "dataset": args.current,
        "schema_validation": {},
        "quality_summary": run_quality_checks(curr_df),
        "anomaly_summary": detect_anomalies(curr_df, contamination=args.contamination),
        "drift_summary": {},
        "contract_violations": [],
        "plain_english_insights": [],
    }

    if args.baseline:
        report["schema_validation"] = validate_schema(base_df, curr_df)
        report["drift_summary"] = detect_drift(base_df, curr_df)

    if args.contract:
        report["contract_violations"] = validate_contract(curr_df, args.contract)

    insights = explain_findings(
        baseline_df=base_df,
        current_df=curr_df,
        drift_results=report["drift_summary"],
        anomaly_count=report["anomaly_summary"]["anomaly_count"],
        contract_violations=report["contract_violations"],
    )
    report["plain_english_insights"] = [line.replace("**", "") for line in insights]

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

    print("\n=== Plain-English Root-Cause Summary ===")
    for line in report["plain_english_insights"]:
        print(f"- {line}")

    high_drift_cols = [
        col for col, info in report["drift_summary"].items()
        if info.get("severity") == "HIGH"
    ]
    schema_failed = bool(report["schema_validation"] and not report["schema_validation"].get("is_compatible", True))
    contract_failed = len(report["contract_violations"]) > 0
    strict_passed = not (high_drift_cols or schema_failed or contract_failed)

    if args.webhook:
        sent = send_webhook_alert(args.webhook, args.current, insights, strict_passed)
        print(f"[Webhook] Alert dispatched: {sent}")

    if args.strict and not strict_passed:
        if schema_failed:
            print(f"[ALERT] Schema mismatch detected: {report['schema_validation']}")
        if high_drift_cols:
            print(f"[ALERT] High drift detected in columns: {', '.join(high_drift_cols)}")
        if contract_failed:
            print(f"[ALERT] {len(report['contract_violations'])} data contract violation(s) detected!")
        sys.exit(1)


if __name__ == "__main__":
    main()