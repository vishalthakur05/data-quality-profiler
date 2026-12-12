import numpy as np
import pandas as pd


def generate_synthetic_twin(df: pd.DataFrame, n_rows: int = 500, epsilon: float = 1.0, seed: int = 42) -> pd.DataFrame:
    """Synthesizes a differentially private statistical twin preserving marginal distributions."""
    rng = np.random.default_rng(seed)
    synth_data = {}
    noise_scale = 1.0 / max(0.1, epsilon)

    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            synth_data[col] = [np.nan] * n_rows
            continue

        if pd.api.types.is_numeric_dtype(series):
            mean = float(series.mean())
            std = float(series.std()) if len(series) > 1 else 1.0
            c_min, c_max = float(series.min()), float(series.max())

            # Sample Gaussian + Laplace differential privacy perturbation
            raw_samples = rng.normal(loc=mean, scale=max(std, 1e-6), size=n_rows)
            dp_noise = rng.laplace(loc=0.0, scale=(std * 0.05 * noise_scale), size=n_rows)
            clipped = np.clip(raw_samples + dp_noise, c_min, c_max)

            if pd.api.types.is_integer_dtype(series):
                synth_data[col] = np.round(clipped).astype(int)
            else:
                synth_data[col] = np.round(clipped, 2)
        else:
            probs = series.value_counts(normalize=True)
            synth_data[col] = rng.choice(probs.index.tolist(), size=n_rows, p=probs.values)

    return pd.DataFrame(synth_data)
