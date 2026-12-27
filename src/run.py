"""Run one method on one dataset and append one CSV line per seed.

Example: python -m src.run --method oifor --dataset toy --seeds 0 1 2
"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score

from src.data import NON_STATIONARY, load_dataset
from src.methods import METHODS
from src.seeds import set_seed, shuffle_data

BATCH_SIZE = 100
FIELDS = ["method", "dataset", "seed", "config", "auc", "time"]


def run_once(method: str, dataset: str, seed: int, config: dict):
    """Return (scores, labels, seconds) for one pass over the stream."""
    X, y = load_dataset(dataset)
    if dataset not in NON_STATIONARY:
        X, y = shuffle_data(X, y, seed)

    set_seed(seed)
    # HST's original benchmark initializes bounds from the complete dataset.
    # This reproduces the authors' protocol, not strictly causal calibration.
    model_config = dict(config)
    if method == "hst":
        model_config["feature_mins"] = X.min(axis=0)
        model_config["feature_maxes"] = X.max(axis=0)
    model = METHODS[method](**model_config)
    scores = []
    start = perf_counter()
    for i in range(0, len(X), BATCH_SIZE):
        batch = X[i:i + BATCH_SIZE]
        model.learn(batch)  # the paper learns each point before scoring it
        scores.append(model.score(batch))
    seconds = perf_counter() - start
    return np.concatenate(scores), y, seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="override hyperparameters, e.g. --set window_size=1024")
    parser.add_argument("--out", type=Path, default=Path("results/runs.csv"))
    args = parser.parse_args()
    config = {k: json.loads(v) for k, v in (item.split("=", 1) for item in args.set)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        scores, y, seconds = run_once(args.method, args.dataset, seed, config)
        row = [args.method, args.dataset, seed, json.dumps(config, sort_keys=True),
               round(roc_auc_score(y, scores), 6), round(seconds, 3)]
        is_new = not args.out.exists()
        with args.out.open("a", newline="") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(FIELDS)
            writer.writerow(row)
        print(dict(zip(FIELDS, row)))


if __name__ == "__main__":
    main()
