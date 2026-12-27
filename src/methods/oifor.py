"""Thin wrapper around the authors' Online Isolation Forest (see third_party/)."""
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path

from numpy import log2

THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party" / "online_isolation_forest"
sys.path.insert(0, str(THIRD_PARTY))

from OnlineIForest import OnlineIForest  # noqa: E402
from OnlineIForest.onlineitree import OnlineITree  # noqa: E402


def paper_path_length(branching_factor: int, max_leaf_samples: int, num_samples: float) -> float:
    """c(n, eta) = log2(n / eta), as in Section 4 of the paper (the authors' code uses base 4).

    Below eta samples it returns 0, like the authors' code: the paper does not cover this case.
    """
    if num_samples < max_leaf_samples:
        return 0
    return log2(num_samples / max_leaf_samples)


@contextmanager
def use_paper_path_length():
    """Put the paper's formula in the authors' class, and always put the original back."""
    original = OnlineITree.__dict__["get_random_path_length"]
    OnlineITree.get_random_path_length = staticmethod(paper_path_length)
    try:
        yield
    finally:
        OnlineITree.get_random_path_length = original


@contextmanager
def use_max_depth(max_depth: float):
    """Cap the depth limit of the trees, and always put the original class back.

    The authors' code reads depth_limit only to decide if a node can be split. The scores call
    get_random_path_length directly, so their formula does not change.
    """
    def set_limit(tree, value):
        tree.__dict__["depth_limit"] = min(value, max_depth)

    OnlineITree.depth_limit = property(lambda tree: tree.__dict__["depth_limit"], set_limit)
    try:
        yield
    finally:
        del OnlineITree.depth_limit


class OIFOR:
    """Online Isolation Forest with the hyperparameters of the paper as defaults.

    paper_depth=False runs the authors' code unchanged, paper_depth=True uses the paper's log2 depth.
    max_depth=None keeps the depth limit of the formula, a number caps it.
    """

    def __init__(self, num_trees: int = 32, window_size: int = 2048, max_leaf_samples: int = 32,
                 paper_depth: bool = False, max_depth: float | None = None):
        self.paper_depth = paper_depth
        self.max_depth = max_depth
        with self.options():
            self.model = OnlineIForest.create(
                num_trees=num_trees,                # tau
                window_size=window_size,            # omega
                max_leaf_samples=max_leaf_samples,  # eta
                n_jobs=1,  # several threads share one generator, which breaks reproducibility
            )

    @contextmanager
    def options(self):
        """Apply the options to the authors' classes during one call only."""
        with (use_paper_path_length() if self.paper_depth else nullcontext(),
              nullcontext() if self.max_depth is None else use_max_depth(self.max_depth)):
            yield

    def learn(self, batch):
        with self.options():
            self.model.learn_batch(batch)

    def score(self, batch):
        with self.options():
            return self.model.score_batch(batch)
