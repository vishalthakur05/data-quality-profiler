from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import pandas as pd

from safe_io import load_extreme_file
from src.quality_checks import run_quality_checks
from src.drift_detector import detect_drift
from src.anomaly_detector import detect_anomalies
from trust_score import compute_trust_score
from explainer import explain_findings
from remediator import auto_remediate

app = FastAPI(
    title="Automated Data Quality & Anomaly Profiler API",
    description="High-throughput REST microservice for automated tabular profiling, drift gating, and self-healing.",
    version="2.0.0",
)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "data-quality-profiler"}


@app.post("/profile")
async def profile_dataset(
    current_file: UploadFile = File(...),
    baseline_file: UploadFile | None = File(None),
    contamination: float = 0.03,
    max_rows: int = 50_000,
):
    curr_bytes = await current_file.read()

    class _Buf:
        def __init__(self, b: bytes):
            self._b = b
        def getvalue(self) -> bytes:
            return self._b

    curr_df, c_notes = load_extreme_file(_Buf(curr_bytes), current_file.filename or "current.csv", max_rows=max_rows)
    if curr_df.empty:
        raise HTTPException(status_code=400, detail=f"Invalid or empty dataset: {c_notes}")

    base_df = None
    if baseline_file is not None:
        base_bytes = await baseline_file.read()
        base_df, _ = load_extreme_file(_Buf(base_bytes), baseline_file.filename or "baseline.csv", max_rows=max_rows)

    quality = run_quality_checks(curr_df)
    anomalies = detect_anomalies(curr_df, contamination=contamination)
    drift = detect_drift(base_df, curr_df) if (base_df is not None and not base_df.empty) else {}
    trust = compute_trust_score(quality, drift, anomalies)
    ref_df = base_df if (base_df is not None and not base_df.empty) else curr_df
    insights = [x.replace("**", "") for x in explain_findings(ref_df, curr_df, drift, anomalies["anomaly_count"])]

    return JSONResponse({
        "dataset": current_file.filename,
        "warnings": c_notes,
        "trust_score": trust,
        "quality_summary": quality,
        "drift_summary": drift,
        "anomaly_summary": {
            "anomaly_count": anomalies["anomaly_count"],
            "anomaly_pct": anomalies["anomaly_pct"],
        },
        "root_cause_insights": insights,
    })


@app.post("/remediate")
async def remediate_dataset(current_file: UploadFile = File(...), max_rows: int = 50_000):
    curr_bytes = await current_file.read()

    class _Buf:
        def __init__(self, b: bytes):
            self._b = b
        def getvalue(self) -> bytes:
            return self._b

    curr_df, _ = load_extreme_file(_Buf(curr_bytes), current_file.filename or "current.csv", max_rows=max_rows)
    if curr_df.empty:
        raise HTTPException(status_code=400, detail="Invalid or empty dataset.")

    cleaned_df, audit_log = auto_remediate(curr_df)
    return {
        "rows_returned": len(cleaned_df),
        "repair_actions": audit_log,
        "cleaned_csv": cleaned_df.to_csv(index=False),
    }
