"""Check the accelerated baseline and centered-window calculations."""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fast_baselines import run_hst, run_rrcf
from prepare_data import FEATURES, ROOT
from run_experiment import SEEDS, get_batch_ends, run_loda
from summarize_results import local_auc


def reference_batches(model, features, batch_ends):
    return np.concatenate([model.fit(batch).score(batch) for batch in np.split(features, batch_ends[:-1])])


def verify_baselines():
    from pysad.models import HalfSpaceTrees, LODA, RobustRandomCutForest

    # Import the reference tree module before resetting the seed.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
        RobustRandomCutForest(num_trees=1)

    source = pd.read_csv(ROOT / "data" / "insects_33_features.csv.gz", nrows=850, float_precision="round_trip")
    batch_ends = get_batch_ends(len(source))
    seed = SEEDS[0]
    for dimensions in (10, 33):
        features = np.ascontiguousarray(source[FEATURES[:dimensions]].to_numpy())
        features[260:270] = features[250]  # Exercise repeated values and eviction.

        np.random.seed(seed)
        reference_hst = HalfSpaceTrees(
            features.min(axis=0), features.max(axis=0), window_size=250, num_trees=4, max_depth=6,
        )
        expected = reference_batches(reference_hst, features, batch_ends)
        np.random.seed(seed)
        np.testing.assert_array_equal(run_hst(features, batch_ends, num_trees=4, max_depth=6), expected)

        np.random.seed(seed)
        reference_rrcf = RobustRandomCutForest(num_trees=4, shingle_size=1, tree_size=256)
        expected = reference_batches(reference_rrcf, features, batch_ends)
        np.testing.assert_array_equal(run_rrcf(features, batch_ends, seed, num_trees=4), expected)

        np.random.seed(seed)
        reference_loda = LODA(num_bins=100, num_random_cuts=32)
        expected = reference_batches(reference_loda, features, batch_ends)
        np.random.seed(seed)
        np.testing.assert_array_equal(run_loda(features, batch_ends), expected)
    print("HST, RRCF, and LODA match the reference scores on both feature configurations.")


def verify_auc():
    rng = np.random.default_rng(42)
    labels = rng.binomial(1, 0.2, size=2_000).astype(np.int8)
    scores = rng.integers(10, 500, size=len(labels))
    window, step = 333, 7
    expected = [
        roc_auc_score(labels[start:start + window], scores[start:start + window])
        for start in range(0, len(labels) - window + 1, step)
    ]
    np.testing.assert_allclose(local_auc(labels, scores, window, step), expected, atol=2e-16, rtol=0)
    np.testing.assert_allclose(local_auc(labels, np.ones_like(scores), window, step), 0.5)
    assert np.isnan(local_auc(np.zeros_like(labels), scores, window, step)).all()
    print(f"Rolling AUC agrees with scikit-learn on all {len(expected)} test windows, including tied scores.")


if __name__ == "__main__":
    verify_baselines()
    verify_auc()
