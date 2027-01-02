"""Read the raw oIFOR runs of the repository. Used by figures.py."""
import csv
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[2] / "results"
DATASETS = ["annthyroid", "satellite", "mammography", "shuttle", "smtp"]
SEEDS = range(30)
DEFAULT = {"num_trees": 32, "window_size": 2048, "max_leaf_samples": 32, "paper_depth": False, "max_depth": None}


def key(dataset, seed, config):
    return dataset, int(seed), json.dumps({**DEFAULT, **config}, sort_keys=True)


AUC = {}
for name in ("depth", "ablation", "depth_threshold"):
    with (RESULTS / f"{name}.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            AUC[key(r["dataset"], r["seed"], json.loads(r["config"]))] = float(r["auc"])


def v(dataset, config={}):
    """AUC of the 30 seeds for one configuration."""
    return np.array([AUC[key(dataset, s, config)] for s in SEEDS])


def summary(name):
    with (RESULTS / f"{name}_summary.csv").open(newline="") as f:
        return {(r["dataset"], r["parameter"], r["value"]): r for r in csv.DictReader(f)}
