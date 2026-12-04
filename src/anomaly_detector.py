import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.03) -> dict:
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty or len(df) < 10:
        return {"anomaly_count": 0, "anomaly_pct": 0.0, "flagged_records": []}

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_imputed = imputer.fit_transform(numeric_df)
    X_scaled = scaler.fit_transform(X_imputed)

    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42,
    )
    preds = model.fit_predict(X_scaled)
    scores = model.decision_function(X_scaled)

    anomaly_indices = np.where(preds == -1)[0]
    flagged_records = []

    for idx in anomaly_indices[:25]:
        z_scores = np.abs(X_scaled[idx])
        top_feat_idx = np.argsort(z_scores)[::-1][:3]
        top_contributors = {
            numeric_df.columns[i]: round(float(z_scores[i]), 2)
            for i in top_feat_idx
        }
        flagged_records.append({
            "row_index": int(idx),
            "anomaly_score": round(float(scores[idx]), 4),
            "top_contributing_features_zscore": top_contributors,
        })

    return {
        "anomaly_count": int(len(anomaly_indices)),
        "anomaly_pct": round((len(anomaly_indices) / len(df)) * 100, 2),
        "flagged_records": flagged_records,
    }
