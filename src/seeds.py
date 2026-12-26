"""Single place where randomness is controlled."""
import random

import numpy as np

# Seeds used in every experiment, for every method (first 3 or 10 for shorter runs).
SEEDS = list(range(30))


def set_seed(seed: int) -> None:
    """Seed the global generators.

    The authors' code draws from the global numpy generator, so it must be
    seeded right before a model is created.
    """
    random.seed(seed)
    np.random.seed(seed)


def shuffle_data(X, y, seed: int):
    """Shuffle a stationary dataset. Same seed = same order for all methods."""
    order = np.random.default_rng(seed).permutation(len(X))
    return X[order], y[order]
