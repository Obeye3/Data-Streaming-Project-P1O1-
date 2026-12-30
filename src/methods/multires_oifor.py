"""Online Isolation Forest with different window and split settings across trees."""

import numpy as np

from src.methods.oifor import OIFOR


class MultiResolutionOIFOR:
    """Split a fixed tree budget between two separately updated forests."""

    def __init__(self, num_trees=32, short_window_size=1024, short_max_leaf_samples=16,
                 long_window_size=4096, long_max_leaf_samples=32, paper_depth=False):
        if num_trees < 2:
            raise ValueError("Two resolutions need at least two trees")
        short_count = num_trees // 2
        long_count = num_trees - short_count
        self.weights = (short_count / num_trees, long_count / num_trees)
        self.forests = (
            OIFOR(num_trees=short_count, window_size=short_window_size,
                  max_leaf_samples=short_max_leaf_samples, paper_depth=paper_depth),
            OIFOR(num_trees=long_count, window_size=long_window_size,
                  max_leaf_samples=long_max_leaf_samples, paper_depth=paper_depth),
        )

    def learn(self, batch):
        for forest in self.forests:
            forest.learn(batch)

    def score(self, batch):
        # Combining logs gives each tree the same weight after its own group's path correction.
        log_scores = [weight * np.log(forest.score(batch)) for weight, forest in zip(self.weights, self.forests)]
        return np.exp(sum(log_scores))
