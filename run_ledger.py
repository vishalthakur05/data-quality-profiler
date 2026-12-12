from datetime import datetime, timedelta
import random
import sqlite3
import pandas as pd


DB_PATH = "telemetry_ledger.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def _init_db():
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS profiler_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp TEXT,
                dataset_name TEXT,
                row_count INTEGER,
                completeness_score REAL,
                anomaly_count INTEGER,
                trust_score REAL,
                status TEXT
            )
            """
        )


def log_profiler_run(dataset_name: str, quality: dict, anomalies: dict, trust: dict) -> None:
    """Thread-safe WAL-mode append of a profiling run snapshot."""
    _init_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO profiler_runs (run_timestamp, dataset_name, row_count, completeness_score, anomaly_count, trust_score, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                dataset_name,
                int(quality.get("row_count", 0)),
                float(quality.get("completeness_score", 0.0)),
                int(anomalies.get("anomaly_count", 0)),
                float(trust.get("score", 0.0)),
                str(trust.get("status", "")),
            ),
        )


def seed_7day_history(dataset_name: str, current_trust: float) -> None:
    """Seeds 7 historical batch runs for multi-day trajectory visualization."""
    _init_db()
    rng = random.Random(42)
    base_time = datetime.now() - timedelta(days=7)
    scores = [96.5, 95.0, 93.2, 88.4, 79.0, 64.5, current_trust]

    with _connect() as conn:
        for idx, sc in enumerate(scores):
            ts = (base_time + timedelta(days=idx + 1)).strftime("%Y-%m-%d %H:%M:%S")
            comp = round(min(100.0, 96.0 + rng.uniform(0, 4.0) if sc > 80 else 97.0), 1)
            anom = int(max(3, (100 - sc) * 0.6))
            status = "HEALTHY" if sc >= 85 else ("WARNING" if sc >= 60 else "CRITICAL")
            conn.execute(
                """
                INSERT INTO profiler_runs (run_timestamp, dataset_name, row_count, completeness_score, anomaly_count, trust_score, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, dataset_name, 1000, comp, anom, round(sc, 1), status),
            )


def load_run_history(limit: int = 50) -> pd.DataFrame:
    """Fetches recent profiling runs ordered chronologically."""
    _init_db()
    with _connect() as conn:
        df = pd.read_sql_query(
            f"SELECT run_timestamp, dataset_name, row_count, completeness_score, anomaly_count, trust_score, status FROM profiler_runs ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )
    return df.iloc[::-1].reset_index(drop=True)
