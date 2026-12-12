import numpy as np
import pandas as pd


def compute_sinkhorn_wasserstein(
    base_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    reg: float = 0.1,
    max_iter: int = 60,
    sample_cap: int = 250,
) -> dict:
    """Computes Multivariate Entropic Optimal Transport (Sinkhorn-Wasserstein) distance."""
    num_cols = [
        c for c in base_df.select_dtypes(include=[np.number]).columns
        if c in curr_df.select_dtypes(include=[np.number]).columns
    ]
    if not num_cols:
        return {"wasserstein_cost": 0.0, "features_mapped": [], "verdict": "No shared numeric features"}

    b_clean = base_df[num_cols].dropna().head(sample_cap).to_numpy(dtype=float)
    c_clean = curr_df[num_cols].dropna().head(sample_cap).to_numpy(dtype=float)
    if len(b_clean) < 10 or len(c_clean) < 10:
        return {"wasserstein_cost": 0.0, "features_mapped": num_cols, "verdict": "Insufficient rows"}

    # Z-score standardize using baseline moments so dimensions share unit scale
    mean = b_clean.mean(axis=0)
    std = np.where(b_clean.std(axis=0) > 1e-8, b_clean.std(axis=0), 1.0)
    X = (b_clean - mean) / std
    Y = (c_clean - mean) / std

    # Pairwise squared Euclidean cost matrix
    diff = X[:, None, :] - Y[None, :, :]
    C = np.sum(diff ** 2, axis=-1)
    C_scale = max(float(np.median(C)), 1e-6)
    C_norm = C / C_scale

    n, m = len(X), len(Y)
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    K = np.exp(-C_norm / reg) + 1e-12
    u = np.ones(n)
    v = np.ones(m)

    for _ in range(max_iter):
        u = a / (K @ v)
        v = b / (K.T @ u)

    transport_plan = u[:, None] * K * v[None, :]
    w_dist = float(np.sqrt(max(0.0, np.sum(transport_plan * C))))

    verdict = (
        "GEOMETRICALLY STABLE"
        if w_dist < 0.65
        else ("MODERATE MANIFOLD WARP" if w_dist < 1.35 else "SEVERE GEOMETRIC TRANSPORT SHIFT")
    )
    return {
        "wasserstein_cost": round(w_dist, 4),
        "features_mapped": num_cols,
        "verdict": verdict,
    }
