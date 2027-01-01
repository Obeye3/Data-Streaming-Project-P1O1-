"""Run the INSECTS benchmark from the authors' Figure 7 in original stream order."""

import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from prepare_data import FEATURES, INSECTS_ROWS, ROOT


sys.path.insert(0, str(ROOT / "vendor"))
MODELS = ("oIFOR", "asdIFOR", "HST", "RRCF", "LODA")
DIMENSIONS = (10, 33)
SEEDS = (42, 43, 44)
BATCH_SIZE = 100


def get_batch_ends(n_rows):
    # Match the boundaries in test_kqt_datasets.py, including its 99-row batches.
    n_batches = n_rows // BATCH_SIZE + 1
    return np.cumsum([len(batch) for batch in np.array_split(np.arange(n_rows), n_batches)])


def run_online_iforest(features, batch_ends):
    from OnlineIForest import OnlineIForest

    forest = OnlineIForest.create(
        num_trees=32, window_size=2048, max_leaf_samples=32, branching_factor=2,
        metric="axisparallel", type="adaptive", subsample=1.0, n_jobs=1,
    )
    scores = np.empty(len(features))
    start = 0
    for stop in batch_ends:
        batch = features[start:stop]
        forest.learn_batch(batch)
        scores[start:stop] = forest.score_batch(batch)
        start = stop
    return scores


def run_asd_iforest(features, batch_ends):
    from pyod.models.iforest import IForest
    from pysad.models.integrations.reference_window_model import ReferenceWindowModel

    # Equivalent to the kwargs-forwarding IForestASD patch in the authors' README.
    forest = ReferenceWindowModel(
        IForest, 2048, 2048, n_estimators=32, max_samples=256, max_features=1.0,
        bootstrap=False, n_jobs=1,
    )
    scores = np.empty(len(features))
    start = 0
    with warnings.catch_warnings():
        # The authors' max_samples is clipped by sklearn while the window fills.
        warnings.filterwarnings("ignore", message=r"max_samples .* is greater than the total number of samples")
        for stop in batch_ends:
            batch = features[start:stop]
            forest.fit(batch)
            scores[start:stop] = forest.model.decision_function(batch)
            start = stop
    return scores


def run_loda(features, batch_ends):
    from pysad.models import LODA

    detector = LODA(num_bins=100, num_random_cuts=32)
    scores = np.empty(len(features))
    start = 0
    for stop in batch_ends:
        batch = features[start:stop]
        detector.fit(batch)
        scores[start:stop] = detector.score(batch)
        if not detector.projections_.any():
            # PySAD 0.2.0 repeatedly zeroes existing projections. Once all are zero,
            # future finite points produce the same histograms and scores.
            scores[stop:] = scores[stop - 1]
            break
        start = stop
    return scores


def run_one(data_dir, output, model_name, dimensions, seed):
    data = pd.read_csv(data_dir / f"insects_{dimensions}_features.csv.gz", float_precision="round_trip")
    if len(data) != INSECTS_ROWS or not np.array_equal(data["id"], np.arange(INSECTS_ROWS)):
        raise ValueError(f"Invalid INSECTS stream order for {dimensions} features")
    features = np.ascontiguousarray(data[FEATURES[:dimensions]].to_numpy(dtype=np.float64))
    batch_ends = get_batch_ends(len(features))
    np.random.seed(seed)
    start = perf_counter()
    if model_name == "oIFOR":
        scores = run_online_iforest(features, batch_ends)
    elif model_name == "asdIFOR":
        scores = run_asd_iforest(features, batch_ends)
    elif model_name == "LODA":
        scores = run_loda(features, batch_ends)
    elif model_name == "HST":
        from fast_baselines import run_hst

        scores = run_hst(features, batch_ends)
    else:
        from fast_baselines import run_rrcf

        scores = run_rrcf(features, batch_ends, seed)
    elapsed = perf_counter() - start
    if scores.shape != (INSECTS_ROWS,) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores for {model_name}, {dimensions} features, seed {seed}")
    with output.with_suffix(".tmp").open("wb") as handle:
        np.savez(handle, scores=scores, elapsed_seconds=elapsed)
    output.with_suffix(".tmp").replace(output)
    return elapsed


def run_benchmark(data_dir, runs_dir, selected_models, workers, force):
    runs_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for model, dimensions, seed in product(selected_models, DIMENSIONS, SEEDS):
        destination = runs_dir / f"{model}_{dimensions}_{seed}.npz"
        if force or not destination.exists():
            jobs.append((destination, model, dimensions, seed))
    if not jobs:
        print("The requested run files are already present.")
        return

    print(f"Starting {len(jobs)} fits using {min(workers, len(jobs))} worker processes.", flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
        futures = {
            executor.submit(run_one, data_dir, destination, model, dimensions, seed): (model, dimensions, seed)
            for destination, model, dimensions, seed in jobs
        }
        for future in as_completed(futures):
            model, dimensions, seed = futures[future]
            print(f"{model:7s} | {dimensions:2d} features | seed {seed} | {future.result():.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true", help="Rerun the selected fits")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run_benchmark(args.data, args.runs, args.models, args.workers, args.force)
