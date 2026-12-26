import numpy as np
from sklearn.metrics import roc_auc_score

from src.run import run_once


def test_same_seed_gives_same_scores():
    first, _, _ = run_once("oifor", "toy", 0, {})
    second, _, _ = run_once("oifor", "toy", 0, {})
    assert np.array_equal(first, second)


def test_different_seeds_give_different_scores():
    first, _, _ = run_once("oifor", "toy", 0, {})
    second, _, _ = run_once("oifor", "toy", 1, {})
    assert not np.array_equal(first, second)


def test_anomalies_are_detected():
    scores, y, _ = run_once("oifor", "toy", 0, {})
    assert roc_auc_score(y, scores) > 0.8
