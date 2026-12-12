import pandas as pd
from src.quality_checks import run_quality_checks
from src.drift_detector import detect_drift
from src.anomaly_detector import detect_anomalies
from contracts import generate_contract, validate_contract
from remediator import auto_remediate
from trust_score import compute_trust_score


def test_end_to_end_pipeline():
    base = pd.read_csv("data/baseline.csv")
    curr = pd.read_csv("data/current.csv")

    quality = run_quality_checks(curr)
    drift = detect_drift(base, curr)
    anomalies = detect_anomalies(curr, contamination=0.03)
    trust = compute_trust_score(quality, drift, anomalies)

    assert quality["row_count"] > 0
    assert 0 <= trust["score"] <= 100

    cleaned, _ = auto_remediate(curr)
    assert cleaned.isna().sum().sum() == 0
