"""Exploratory test: does the AUC drop when the depth limit of the authors' code passes 3?

The limit is log4(n / 32) and the window briefly holds omega + 100 points while a batch is learned,
so the limit passes 3 when omega > 1948. With max_depth=3 the trees cannot use the extra level.

Example: python -m src.depth_threshold --jobs 4
"""
import sys

from src.ablation import ABLATION_CSV, DEPTH_CSV, RESULTS, main

THRESHOLD_CSV = RESULTS / "depth_threshold.csv"
OMEGAS = [1800, 1948, 2200, 2600]
# The first configuration is the reference, omega = 2048. Its runs are already saved.
CONFIGS = [{"paper_depth": False}] + [{"window_size": w} for w in OMEGAS] + [{"max_depth": 3}]

if __name__ == "__main__":
    sys.exit(main(configs=CONFIGS, saved_csvs=(DEPTH_CSV, ABLATION_CSV), default_out=THRESHOLD_CSV))
