"""Split the run time of asdIFOR and oIFOR into the first 2,100 points and the rest of the stream.

In PySAD 0.2.0, asdIFOR trains a new forest for every point until its first window of 2,048 points
is full, and then one forest every 2,048 points. This script measures how much that start costs.

Example: python -m src.startup_cost --datasets satellite --seeds 0 1 2
"""
import argparse
import csv
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
from pyod.models.iforest import IForest
from sklearn.metrics import roc_auc_score

from src.data import load_dataset
from src.methods import METHODS
from src.run import BATCH_SIZE
from src.seeds import set_seed, shuffle_data

START = 2100  # first multiple of the batch size after the first window of 2,048 points
FIELDS = ["method", "dataset", "seed", "n_points", "auc", "start_seconds", "rest_seconds", "start_fits", "rest_fits"]


def measure(method, dataset, seed):
    X, y = shuffle_data(*load_dataset(dataset), seed)
    set_seed(seed)
    model = METHODS[method]()
    fits, original = [0], IForest.fit

    def counted_fit(self, *args, **kwargs):
        fits[0] += 1
        return original(self, *args, **kwargs)

    IForest.fit = counted_fit
    try:
        scores, begin = [], perf_counter()
        for i in range(0, len(X), BATCH_SIZE):
            batch = X[i:i + BATCH_SIZE]
            model.learn(batch)
            scores.append(model.score(batch))
            if i + BATCH_SIZE == START:
                middle, start_fits = perf_counter(), fits[0]
        end = perf_counter()
    finally:
        IForest.fit = original
    return [method, dataset, seed, len(X), round(roc_auc_score(y, np.concatenate(scores)), 6),
            round(middle - begin, 3), round(end - middle, 3), start_fits, fits[0] - start_fits]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=Path("results/startup_cost.csv"))
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="max_samples")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        for seed in args.seeds:
            for method in ("oifor", "asdifor"):
                row = measure(method, dataset, seed)
                is_new = not args.out.exists()
                with args.out.open("a", newline="") as handle:
                    writer = csv.writer(handle)
                    if is_new:
                        writer.writerow(FIELDS)
                    writer.writerow(row)
                print(dict(zip(FIELDS, row)), flush=True)


if __name__ == "__main__":
    main()
