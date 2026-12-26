"""Thin wrapper around the authors' Online Isolation Forest (see third_party/)."""
import sys
from pathlib import Path

THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party" / "online_isolation_forest"
sys.path.insert(0, str(THIRD_PARTY))

from OnlineIForest import OnlineIForest  # noqa: E402


class OIFOR:
    """Online Isolation Forest with the hyperparameters of the paper as defaults."""

    def __init__(self, num_trees: int = 32, window_size: int = 2048, max_leaf_samples: int = 32):
        self.model = OnlineIForest.create(
            num_trees=num_trees,                # tau
            window_size=window_size,            # omega
            max_leaf_samples=max_leaf_samples,  # eta
            n_jobs=1,  # several threads share one generator, which breaks reproducibility
        )

    def learn(self, batch):
        self.model.learn_batch(batch)

    def score(self, batch):
        return self.model.score_batch(batch)
