"""PySAD 0.2.0 baselines, with the same batch interface as OIFOR."""
import numpy as np
from pyod.models.iforest import IForest
from pysad.models import IForestASD, HalfSpaceTrees, RobustRandomCutForest, LODA
from pysad.models.integrations.reference_window_model import ReferenceWindowModel


class PatchedIForestASD(IForestASD):
    """Forward Isolation Forest hyperparameters through the PySAD constructor."""

    def __init__(self, window_size=2048, **model_kwargs):
        ReferenceWindowModel.__init__(
            self, model_cls=IForest, window_size=window_size,
            sliding_size=window_size, **model_kwargs
        )


class PySADAdapter:
    """Expose the team's learn/score interface without changing PySAD internals."""

    def __init__(self, model):
        self.model = model

    def learn(self, batch):
        self.model.fit(batch)

    def score(self, batch):
        return np.asarray(self.model.score(batch), dtype=float).reshape(-1)


def asdifor(window_size=2048, num_trees=32, max_samples=256):
    return PySADAdapter(PatchedIForestASD(
        window_size=window_size,
        n_estimators=num_trees,
        max_samples=max_samples,
        max_features=1.0,
        bootstrap=False,
        n_jobs=1,
    ))


def hst(feature_mins, feature_maxes, window_size=250, num_trees=32, max_depth=15):
    lower = np.asarray(feature_mins, dtype=float)
    upper = np.asarray(feature_maxes, dtype=float)
    # Guard constant features against degenerate intervals.
    upper = np.where(upper > lower, upper, lower + 1e-8)
    return PySADAdapter(HalfSpaceTrees(
        feature_mins=lower, feature_maxes=upper,
        window_size=window_size, num_trees=num_trees, max_depth=max_depth,
    ))


def rrcf(num_trees=32, tree_size=256, shingle_size=1):
    return PySADAdapter(RobustRandomCutForest(
        num_trees=num_trees, tree_size=tree_size, shingle_size=shingle_size,
    ))


def loda(num_bins=100, num_random_cuts=32):
    return PySADAdapter(LODA(num_bins=num_bins, num_random_cuts=num_random_cuts))
