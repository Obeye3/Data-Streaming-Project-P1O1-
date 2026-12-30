"""Evaluate the mixed forest and single-setting controls with the team's runner."""

import os

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.prepare_data import INSECTS_DRIFT, SYNTHETIC_DRIFT
from src.run import run_once
from src.seeds import SEEDS


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "default": ("oifor", {"num_trees": 32, "window_size": 2048, "max_leaf_samples": 32}),
    "short": ("oifor", {"num_trees": 32, "window_size": 1024, "max_leaf_samples": 16}),
    "long": ("oifor", {"num_trees": 32, "window_size": 4096, "max_leaf_samples": 32}),
    "mixed": ("multires_oifor", {"num_trees": 32, "short_window_size": 1024,
                              "short_max_leaf_samples": 16, "long_window_size": 4096,
                              "long_max_leaf_samples": 32}),
}
DATASETS = ("insects", "synthetic_drift", "satellite")
DRIFTS = {"insects": INSECTS_DRIFT, "synthetic_drift": (SYNTHETIC_DRIFT,)}
CURVE_WINDOW = 5000
CURVE_STEP = 100
DRIFT_HORIZON = 2500
RECOVERY_STEP = 250
RECOVERY_TOLERANCE = 0.02


def config_text(name):
    return json.dumps(CONFIGS[name][1], sort_keys=True)


def cache_path(cache, dataset, name, seed):
    return cache / f"{dataset}__{name}__{seed}.npz"


def fit(dataset, name, seed, cache):
    method, config = CONFIGS[name]
    scores, labels, seconds = run_once(method, dataset, seed, config)
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError(f"Invalid score vector for {dataset}, {name}, seed {seed}")
    path = cache_path(cache, dataset, name, seed)
    with path.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle, scores=scores, y=labels, elapsed_seconds=seconds, config=config_text(name))
    path.with_suffix(".tmp").replace(path)
    return roc_auc_score(labels, scores), seconds


def auc(labels, scores):
    return roc_auc_score(labels, scores) if 0 < np.count_nonzero(labels) < len(labels) else np.nan


def recovery_delay(labels, scores, drift, next_change, threshold):
    ends = range(drift + DRIFT_HORIZON, next_change + 1, RECOVERY_STEP)
    for stop in ends:
        start = stop - DRIFT_HORIZON
        if auc(labels[start:stop], scores[start:stop]) >= threshold:
            return stop - drift
    return np.nan


def summarize(keys, cache, out):
    runs, drift_runs, curve_runs = [], [], []
    for dataset, name, seed in keys:
        with np.load(cache_path(cache, dataset, name, seed)) as result:
            scores = result["scores"]
            labels = result["y"]
            seconds = result["elapsed_seconds"].item()
        post_auc = []
        drift_points = DRIFTS.get(dataset, ())
        regime_ends = (*drift_points[1:], len(labels))
        for point, next_change in zip(drift_points, regime_ends):
            before = slice(point - DRIFT_HORIZON, point)
            after = slice(point, point + DRIFT_HORIZON)
            before_auc = auc(labels[before], scores[before])
            after_auc = auc(labels[after], scores[after])
            threshold = before_auc - RECOVERY_TOLERANCE
            delay = recovery_delay(labels, scores, point, next_change, threshold)
            post_auc.append(after_auc)
            drift_runs.append({
                "dataset": dataset, "setting": name, "seed": seed, "drift_position": point,
                "window_size": DRIFT_HORIZON, "anomalies_before": int(labels[before].sum()),
                "anomalies_after": int(labels[after].sum()), "auc_before": before_auc,
                "auc_after": after_auc, "auc_change": after_auc - before_auc,
                "recovery_threshold": threshold, "recovery_samples": delay,
                "samples_until_next_change_or_end": next_change - point,
            })
        if dataset in DRIFTS:
            for start in range(0, len(labels) - CURVE_WINDOW + 1, CURVE_STEP):
                stop = start + CURVE_WINDOW
                curve_runs.append({
                    "dataset": dataset, "setting": name, "seed": seed,
                    "sample_center": start + CURVE_WINDOW // 2,
                    "local_auc": auc(labels[start:stop], scores[start:stop]),
                })
        valid_post = [value for value in post_auc if np.isfinite(value)]
        runs.append({
            "dataset": dataset, "setting": name, "seed": seed, "config": config_text(name),
            "n_samples": len(labels), "global_auc": roc_auc_score(labels, scores),
            "mean_post_drift_auc": np.mean(valid_post) if valid_post else np.nan,
            "valid_drifts": len(valid_post), "seconds": seconds,
        })

    out.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(runs)
    run_summary = runs.groupby(["dataset", "setting"], sort=False).agg(
        runs=("seed", "size"), median_global_auc=("global_auc", "median"),
        median_post_drift_auc=("mean_post_drift_auc", "median"), median_seconds=("seconds", "median"),
    ).reset_index()
    runs.to_csv(out / "extension_runs.csv", index=False)
    run_summary.to_csv(out / "extension_summary.csv", index=False)
    if drift_runs:
        pd.DataFrame(drift_runs).to_csv(out / "extension_drift_auc.csv", index=False)
    if curve_runs:
        curves = pd.DataFrame(curve_runs)
        curve_summary = curves.groupby(["dataset", "setting", "sample_center"], sort=False).local_auc.agg(
            median_auc="median", min_auc="min", max_auc="max",
        ).reset_index()
        curves.to_csv(out / "extension_local_auc_by_run.csv", index=False)
        curve_summary.to_csv(out / "extension_local_auc.csv", index=False)
    print(run_summary.round(4).to_string(index=False), flush=True)


def benchmark(datasets, seeds, workers, cache, out, rerun):
    keys = list(product(datasets, CONFIGS, seeds))
    cache.mkdir(parents=True, exist_ok=True)
    todo = []
    for dataset, name, seed in keys:
        path = cache_path(cache, dataset, name, seed)
        if rerun or not path.exists():
            todo.append((dataset, name, seed))
        else:
            with np.load(path) as result:
                if result["config"].item() != config_text(name):
                    todo.append((dataset, name, seed))
    print(f"{len(keys)} requested runs, {len(todo)} to compute", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as pool:
            futures = {pool.submit(fit, *key, cache): key for key in todo}
            for index, future in enumerate(as_completed(futures), start=1):
                dataset, name, seed = futures[future]
                value, seconds = future.result()
                print(f"[{index}/{len(todo)}] {dataset} | {name} | seed {seed} | AUC {value:.4f} | {seconds:.1f} s", flush=True)
    summarize(keys, cache, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS[:3])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "extension_runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "person_c")
    parser.add_argument("--rerun", action="store_true", help="Refit cached runs after changing dataset bytes or model code")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.datasets)) != len(args.datasets):
        parser.error("Datasets and seeds must be unique")
    benchmark(args.datasets, args.seeds, args.workers, args.cache, args.out, args.rerun)


if __name__ == "__main__":
    main()
