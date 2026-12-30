import numpy as np

from src.data import make_toy
from src.methods import METHODS


def test_mixed_forest_keeps_two_windows_and_uses_tree_count_weights():
    features, _ = make_toy(n=400)
    np.random.seed(0)
    model = METHODS["multires_oifor"](
        num_trees=7, short_window_size=64, long_window_size=256,
        short_max_leaf_samples=8, long_max_leaf_samples=16,
    )
    for batch in np.array_split(features, 4):
        model.learn(batch)

    short, long = model.forests
    assert (short.model.num_trees, long.model.num_trees) == (3, 4)
    assert (len(short.model.data_window), len(long.model.data_window)) == (64, 256)
    batch = features[-25:]
    expected = short.score(batch) ** (3 / 7) * long.score(batch) ** (4 / 7)
    np.testing.assert_allclose(model.score(batch), expected, atol=1e-14, rtol=0)
