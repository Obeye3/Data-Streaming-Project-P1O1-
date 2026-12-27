import numpy as np
import pytest

from src.data import make_toy
from src.methods.oifor import OIFOR, OnlineITree
from src.run import BATCH_SIZE, run_once


def is_original():
    return "depth_limit" not in OnlineITree.__dict__


def deepest_leaf(node):
    return node.depth if node.children is None else max(map(deepest_leaf, node.children))


def test_default_scores_do_not_change():
    # test_paper_depth.py compares the default with the authors' code called directly.
    expected = run_once("oifor", "toy", 0, {})[0]
    assert np.array_equal(run_once("oifor", "toy", 0, {"max_depth": None})[0], expected)
    assert np.array_equal(run_once("oifor", "toy", 0, {"max_depth": 100})[0], expected)  # a cap never reached


def test_cap_only_acts_when_the_limit_passes_it():
    default = run_once("oifor", "toy", 0, {})[0]
    capped = run_once("oifor", "toy", 0, {"max_depth": 3})[0]
    # The limit is still under 3 with 2000 points: same trees and same score formula, so same scores.
    assert np.array_equal(capped[:2000], default[:2000])
    assert not np.array_equal(capped[2000:], default[2000:])


@pytest.mark.parametrize("max_depth, expected", [(None, 4), (3, 3)])
def test_cap_limits_the_leaf_depth(max_depth, expected):
    X, _ = make_toy()
    np.random.seed(0)
    model = OIFOR(max_depth=max_depth)
    deepest = 0
    for i in range(0, len(X), BATCH_SIZE):
        model.learn(X[i:i + BATCH_SIZE])
        deepest = max(deepest, *(deepest_leaf(tree.root) for tree in model.model.trees))
        assert is_original()
    assert deepest == expected


@pytest.mark.parametrize("method, inner", [("learn", "learn_batch"), ("score", "score_batch")])
def test_original_class_is_restored_after_an_error(monkeypatch, method, inner):
    model = OIFOR(max_depth=3)

    def fail(batch):
        assert not is_original()  # the cap is active during the call
        raise RuntimeError("stop")

    monkeypatch.setattr(model.model, inner, fail)
    with pytest.raises(RuntimeError, match="stop"):
        getattr(model, method)(None)
    assert is_original()
