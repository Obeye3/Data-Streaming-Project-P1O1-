"""Dataset loading. Every loader returns X (n, d) as floats and y (n,), 1 = anomaly."""
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Drift streams keep their original chronology in the experiment runner.
NON_STATIONARY = {"insects", "insects_10", "synthetic_drift"}


def make_toy(n: int = 5000, d: int = 5):
    """Small generated dataset (5% anomalies), only used to check the pipeline."""
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.05).astype(int)
    X = rng.normal(size=(n, d))
    X[y == 1] *= 4
    return X, y


def load_dataset(name: str):
    """Load data/<name>.npz, which must contain the arrays X and y."""
    if name == "toy":
        return make_toy()
    path = DATA_DIR / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download the datasets first.")
    with np.load(path) as f:
        return f["X"].astype(float), f["y"].astype(int)
