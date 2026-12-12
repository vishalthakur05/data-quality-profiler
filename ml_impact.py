import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split


def simulate_downstream_ml_impact(base_df: pd.DataFrame, curr_df: pd.DataFrame) -> dict | None:
    """Trains a surrogate ML model on baseline data and measures performance drop on current data."""
    shared_cols = [c for c in base_df.columns if c in curr_df.columns]
    if len(shared_cols) < 2:
        return None

    target_col = shared_cols[-1]
    feature_cols = [c for c in shared_cols[:-1] if pd.api.types.is_numeric_dtype(base_df[c])]
    if not feature_cols:
        return None

    b_clean = base_df[feature_cols + [target_col]].dropna()
    c_clean = curr_df[feature_cols + [target_col]].dropna()
    if len(b_clean) < 40 or len(c_clean) < 20:
        return None

    X_base = b_clean[feature_cols]
    y_base = b_clean[target_col]
    X_curr = c_clean[feature_cols]
    y_curr = c_clean[target_col]

    is_classification = (not pd.api.types.is_numeric_dtype(y_base)) or (y_base.nunique() <= 10)

    X_tr, X_val, y_tr, y_val = train_test_split(X_base, y_base, test_size=0.25, random_state=42)

    if is_classification:
        model = RandomForestClassifier(n_estimators=60, random_state=42)
        model.fit(X_tr, y_tr)
        base_score = float(accuracy_score(y_val, model.predict(X_val)))
        curr_score = float(accuracy_score(y_curr, model.predict(X_curr)))
        metric_name = "Classification Accuracy"
    else:
        model = RandomForestRegressor(n_estimators=60, random_state=42)
        model.fit(X_tr, y_tr)
        base_score = float(max(0.0, r2_score(y_val, model.predict(X_val))))
        curr_score = float(max(0.0, r2_score(y_curr, model.predict(X_curr))))
        metric_name = "Regression R2 Score"

    degradation = round((base_score - curr_score) * 100.0, 2)
    return {
        "target_column": target_col,
        "features_used": feature_cols,
        "metric_name": metric_name,
        "baseline_score": round(base_score * 100.0, 2),
        "current_score": round(curr_score * 100.0, 2),
        "degradation_pct": degradation,
    }
