"""Measure the depth of the leaves at the end of the stream, with both depth formulas.

Run from this folder: python leaf_depth.py   (writes leaf_depth.csv, needs the datasets in data/)
"""
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from src.seeds import set_seed, shuffle_data  # noqa: E402

# load only the oIFOR wrapper, without the other methods
spec = importlib.util.spec_from_file_location("oifor", ROOT / "src" / "methods" / "oifor.py")
oifor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oifor)


def leaves(node):
    if node.children is None:
        yield node
    else:
        for child in node.children:
            yield from leaves(child)


with open("leaf_depth.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["dataset", "seed", "paper_depth", "deepest_leaf", "share_of_points_in_deepest", "mean_point_depth"])
    for dataset in ("annthyroid", "satellite", "mammography", "shuttle", "smtp"):
        with np.load(ROOT / "data" / f"{dataset}.npz") as z:
            X, y = z["X"].astype(float), z["y"]
        for seed in range(3):
            Xs, _ = shuffle_data(X, y, seed)
            for paper_depth in (False, True):
                set_seed(seed)
                model = oifor.OIFOR(paper_depth=paper_depth)
                for i in range(0, len(Xs), 100):
                    model.learn(Xs[i:i + 100])
                found = [(leaf.depth, leaf.data_size) for tree in model.model.trees for leaf in leaves(tree.root)]
                depth, size = np.array(found).T
                deepest = depth.max()
                row = [dataset, seed, paper_depth, deepest, round(size[depth == deepest].sum() / size.sum(), 3),
                       round((depth * size).sum() / size.sum(), 3)]
                out.writerow(row)
                print(*row)
