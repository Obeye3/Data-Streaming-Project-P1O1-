import numpy as np
import pytest

from src.data import make_toy
from src.methods.oifor import OIFOR, OnlineIForest, OnlineITree
from src.run import BATCH_SIZE, run_once
from src.seeds import set_seed, shuffle_data

ORIGINAL = OnlineITree.__dict__["get_random_path_length"]


def is_original():
    return OnlineITree.__dict__["get_random_path_length"] is ORIGINAL


def test_original_function_is_restored_after_each_call():
    X, _ = make_toy(n=300)
    model = OIFOR(paper_depth=True)
    assert is_original()
    model.learn(X)
    assert is_original()
    model.score(X)
    assert is_original()


@pytest.mark.parametrize("method, inner", [("learn", "learn_batch"), ("score", "score_batch")])
def test_original_function_is_restored_after_an_error(monkeypatch, method, inner):
    model = OIFOR(paper_depth=True)

    def fail(batch):
        assert not is_original()  # the paper's formula is active during the call
        raise RuntimeError("stop")

    monkeypatch.setattr(model.model, inner, fail)
    with pytest.raises(RuntimeError, match="stop"):
        getattr(model, method)(None)
    assert is_original()


def test_default_gives_the_scores_of_the_authors_code():
    # Same loop as run_once, but calling the authors' code directly, as the wrapper did before paper_depth.
    X, y = make_toy()
    X, _ = shuffle_data(X, y, 0)
    set_seed(0)
    model = OnlineIForest.create(num_trees=32, window_size=2048, max_leaf_samples=32, n_jobs=1)
    expected = []
    for i in range(0, len(X), BATCH_SIZE):
        model.learn_batch(X[i:i + BATCH_SIZE])
        expected.append(model.score_batch(X[i:i + BATCH_SIZE]))
    expected = np.concatenate(expected)

    assert np.array_equal(run_once("oifor", "toy", 0, {})[0], expected)
    assert np.array_equal(run_once("oifor", "toy", 0, {"paper_depth": False})[0], expected)
    assert not np.array_equal(run_once("oifor", "toy", 0, {"paper_depth": True})[0], expected)


def test_two_models_in_one_process_do_not_affect_each_other():
    X, _ = make_toy(n=3000)
    batches = [X[i:i + BATCH_SIZE] for i in range(0, len(X), BATCH_SIZE)]

    def run_alone(paper_depth):
        set_seed(0)
        model = OIFOR(paper_depth=paper_depth)
        scores = []
        for batch in batches:
            model.learn(batch)
            scores.append(model.score(batch))
        return np.concatenate(scores)

    expected = {flag: run_alone(flag) for flag in (False, True)}

    # Alternate the two models batch by batch, giving each one its own random state.
    models, states, scores = {}, {}, {False: [], True: []}
    for flag in (False, True):
        set_seed(0)
        models[flag] = OIFOR(paper_depth=flag)
        states[flag] = np.random.get_state()
    for batch in batches:
        for flag in (False, True):
            np.random.set_state(states[flag])
            models[flag].learn(batch)
            scores[flag].append(models[flag].score(batch))
            states[flag] = np.random.get_state()
    for flag in (False, True):
        assert np.array_equal(np.concatenate(scores[flag]), expected[flag])
