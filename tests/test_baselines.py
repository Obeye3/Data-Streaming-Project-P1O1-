import numpy as np
import pytest

from src.methods.baselines import asdifor, hst, rrcf, loda


@pytest.mark.parametrize("name", ["asdifor", "hst", "rrcf", "loda"])
def test_baseline_batch_interface(name):
    X = np.random.default_rng(42).normal(size=(64, 4))
    np.random.seed(42)
    if name == "asdifor":
        model = asdifor(window_size=32, num_trees=2, max_samples=16)
    elif name == "hst":
        model = hst(X.min(0), X.max(0), window_size=8, num_trees=2, max_depth=3)
    elif name == "rrcf":
        model = rrcf(num_trees=2, tree_size=32)
    else:
        model = loda(num_bins=10, num_random_cuts=4)
    for batch in (X[:32], X[32:]):
        model.learn(batch)
        scores = model.score(batch)
        assert scores.shape == (len(batch),)
        assert np.isfinite(scores).all()
