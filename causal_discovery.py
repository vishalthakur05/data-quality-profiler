import numpy as np
import pandas as pd


def discover_causal_dag(df: pd.DataFrame, edge_threshold: float = 0.25) -> tuple[list[dict], str]:
    """Infers directed causal feature links via variance-ordering & partial correlation."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    clean_df = df[num_cols].dropna()
    if len(num_cols) < 2 or len(clean_df) < 20:
        return [], ""

    corr = clean_df.corr().fillna(0.0)
    # Order nodes from exogenous/low-entropy drivers to downstream outcomes
    node_order = sorted(num_cols, key=lambda c: float(clean_df[c].skew() ** 2))

    edges = []
    mermaid_lines = ["graph LR"]

    for i in range(len(node_order)):
        for j in range(i + 1, len(node_order)):
            src, dst = node_order[i], node_order[j]
            r_xy = float(corr.loc[src, dst])
            if abs(r_xy) < edge_threshold:
                continue

            # Partial correlation check controlling for third variables
            spurious = False
            for k in range(len(node_order)):
                if k in (i, j):
                    continue
                z = node_order[k]
                r_xz = float(corr.loc[src, z])
                r_yz = float(corr.loc[dst, z])
                denom = np.sqrt(max(1e-8, (1 - r_xz ** 2) * (1 - r_yz ** 2)))
                partial_r = (r_xy - r_xz * r_yz) / denom
                if abs(partial_r) < edge_threshold * 0.5:
                    spurious = True
                    break

            if not spurious:
                edges.append({
                    "causal_driver": src,
                    "downstream_effect": dst,
                    "direct_strength": round(r_xy, 3),
                    "mechanism": "Positive Driver" if r_xy > 0 else "Inverse Driver",
                })
                mermaid_lines.append(f"    {src} -->|{r_xy:+.2f}| {dst}")

    mermaid_code = "\n".join(mermaid_lines) if len(mermaid_lines) > 1 else ""
    return edges, mermaid_code
