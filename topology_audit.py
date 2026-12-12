import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform


def compute_topological_betti_numbers(df: pd.DataFrame, epsilon_quantile: float = 0.25, sample_cap: int = 200) -> dict:
    """Computes Vietoris-Rips Betti-0 (components) and Betti-1 (1D cycles/voids) on standardized point cloud."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    clean = df[num_cols].dropna().head(sample_cap).to_numpy(dtype=float)
    if len(num_cols) < 2 or len(clean) < 15:
        return {"betti_0": 0, "betti_1": 0, "euler_characteristic": 0, "topology_status": "Insufficient numeric dimensions"}

    std = np.where(clean.std(axis=0) > 1e-8, clean.std(axis=0), 1.0)
    normed = (clean - clean.mean(axis=0)) / std

    dist_vec = pdist(normed, metric="euclidean")
    eps = float(np.quantile(dist_vec, epsilon_quantile))
    dist_mat = squareform(dist_vec)

    # Adjacency graph at Vietoris-Rips radius eps
    adj = (dist_mat <= eps) & (dist_mat > 0)
    num_vertices = len(normed)
    num_edges = int(np.sum(adj) // 2)

    # Betti-0: connected components via MST edge count below radius eps
    mst = minimum_spanning_tree(dist_mat).toarray()
    mst_edges_within_eps = int(np.sum((mst > 0) & (mst <= eps)))
    betti_0 = max(1, num_vertices - mst_edges_within_eps)

    # Betti-1 (1D topological holes / cycles): |E| - |V| + beta_0
    betti_1 = max(0, num_edges - num_vertices + betti_0)
    euler_char = betti_0 - betti_1

    status = (
        "COHESIVE SINGLE MANIFOLD"
        if betti_0 <= 3
        else f"FRAGMENTED MANIFOLD ({betti_0} disconnected clusters)"
    )
    return {
        "betti_0": int(betti_0),
        "betti_1": int(betti_1),
        "euler_characteristic": int(euler_char),
        "filtration_radius": round(eps, 3),
        "topology_status": status,
    }
