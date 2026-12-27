"""Ablation of the oIFOR hyperparameters, one at a time, in parallel processes.

Example: python -m src.ablation --jobs 4
A restart skips the runs already saved in the output file or in results/depth.csv.
"""
import os

# One numerical thread per process. Set before numpy is loaded, and inherited by the worker processes.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
import json
import multiprocessing
import signal
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from inspect import signature
from pathlib import Path

from sklearn.metrics import roc_auc_score

from src.data import load_dataset
from src.methods.oifor import OIFOR
from src.run import FIELDS, run_once
from src.seeds import SEEDS

RESULTS = Path(__file__).resolve().parents[1] / "results"
DEPTH_CSV = RESULTS / "depth.csv"  # earlier runs, only read
ABLATION_CSV = RESULTS / "ablation.csv"

DATASETS = ["annthyroid", "satellite", "mammography", "shuttle", "smtp"]
DEFAULT = {name: p.default for name, p in signature(OIFOR).parameters.items()}
GRID = {
    "max_leaf_samples": [8, 16, 64, 128],         # eta
    "window_size": [256, 512, 1024, 4096, 8192],  # omega
    "num_trees": [8, 16, 64, 128],                # tau
    "paper_depth": [True],
}
# The default is written as in depth.csv.
CONFIGS = [{"paper_depth": False}] + [{name: value} for name, values in GRID.items() for value in values]


def run_key(dataset: str, seed: int, config: dict):
    """Identify a run by its full configuration, so that {} and {"paper_depth": false} are the same."""
    return dataset, int(seed), json.dumps({**DEFAULT, **config}, sort_keys=True)


def read_runs(*paths):
    """Return the saved oIFOR runs as (key, auc, time)."""
    runs = []
    for path in paths:
        if path.exists():
            with path.open(newline="") as f:
                runs += [(run_key(r["dataset"], r["seed"], json.loads(r["config"])), float(r["auc"]), float(r["time"]))
                         for r in csv.DictReader(f) if r["method"] == "oifor"]
    return runs


def drop_incomplete_line(path: Path):
    """Remove a last line that was cut in the middle of a write. Its run is then done again."""
    if path.exists():
        content = path.read_bytes()
        if content and not content.endswith(b"\n"):
            path.write_bytes(content[:content.rfind(b"\n") + 1])
            print("Removed an incomplete last line from", path.name)


def run_job(dataset: str, seed: int, config: dict):
    """Do one run in a worker process and return its CSV line."""
    scores, y, seconds = run_once("oifor", dataset, seed, config)
    return ["oifor", dataset, seed, json.dumps(config, sort_keys=True),
            round(roc_auc_score(y, scores), 6), round(seconds, 3)]


def remaining_time(keys, times: dict, sizes: dict, jobs: int) -> str:
    """Estimate the time left: mean time of the same configuration, or points * trees when it was never run."""
    def work(dataset, config):
        return sizes[dataset] * json.loads(config)["num_trees"]

    known = {k: sum(v) / len(v) for k, v in times.items()}
    rate = sum(known.values()) / sum(work(*k) for k in known)
    seconds = sum(known.get((d, c), rate * work(d, c)) for d, _, c in keys) / jobs
    return f"{int(seconds // 3600)} h {int(seconds % 3600 // 60):02d} min {int(seconds % 60):02d} s"


def report(expected: list, paths: list, failed: dict) -> bool:
    """Print missing, duplicate and failed runs. Return True if there is no problem."""
    counts = Counter(key for key, _, _ in read_runs(*paths))
    problems = {
        "Missing": [k for k in expected if counts[k] == 0],
        "Duplicate": [k for k in expected if counts[k] > 1],
        "Failed": list(failed),
    }
    print(f"\nExpected runs: {len(expected)}, found: {sum(counts[k] > 0 for k in expected)}")
    for name, keys in problems.items():
        print(f"{name}: {len(keys)}")
        for key in keys[:20]:
            print("  ", *key, failed.get(key, ""))
        if len(keys) > 20:
            print("   ...")
    return not any(problems.values())


def main(argv=None, configs=None, saved_csvs=(DEPTH_CSV,), default_out=ABLATION_CSV) -> int:
    """Run a grid. The runs found in saved_csvs or in the output file are not done again."""
    configs = configs or CONFIGS
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4, help="number of parallel processes")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", type=Path, default=default_out)
    args = parser.parse_args(argv)

    sizes = {d: len(load_dataset(d)[0]) for d in args.datasets}  # also stops now if a dataset is missing
    args.out.parent.mkdir(parents=True, exist_ok=True)
    drop_incomplete_line(args.out)

    jobs = {run_key(d, s, c): (d, s, c) for s in args.seeds for d in args.datasets for c in configs}
    saved = read_runs(*saved_csvs, args.out)
    done = {key for key, _, _ in saved}
    todo = {key: job for key, job in jobs.items() if key not in done}
    times = defaultdict(list)  # only used to estimate the remaining time
    for (dataset, _, config), _, seconds in saved:
        if dataset in sizes:
            times[dataset, config].append(seconds)
    print(f"{len(jobs)} runs: {len(jobs) - len(todo)} already saved, {len(todo)} to do with {args.jobs} processes",
          flush=True)

    failed, left = {}, dict(todo)
    # The parent keeps the file open and is the only one to write. Workers ignore Ctrl+C: the parent handles it.
    with args.out.open("a", newline="") as f, ProcessPoolExecutor(
            args.jobs, mp_context=multiprocessing.get_context("spawn"),
            initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_IGN)) as pool:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(FIELDS)
        try:
            futures = {pool.submit(run_job, *job): key for key, job in todo.items()}
            for n, future in enumerate(as_completed(futures), 1):
                key = futures[future]
                dataset, seed, config = left.pop(key)
                label = f"[{n}/{len(todo)}] seed {seed} {dataset} {json.dumps(config)}"
                try:
                    row = future.result()
                except BrokenProcessPool:
                    print("A worker process died. Start the same command again to continue.")
                    break
                except Exception as error:
                    failed[key] = repr(error)
                    print(f"{label}: FAILED {error!r}", flush=True)
                    continue
                writer.writerow(row)
                f.flush()
                times[dataset, key[2]].append(row[-1])
                print(f"{label}: AUC {row[-2]:.4f}, about {remaining_time(left, times, sizes, args.jobs)} left",
                      flush=True)
        except KeyboardInterrupt:
            print("Stopped. Start the same command again to continue.")
            pool.shutdown(wait=False, cancel_futures=True)
            for process in multiprocessing.active_children():
                process.terminate()

    return 0 if report(list(jobs), [*saved_csvs, args.out], failed) else 1


if __name__ == "__main__":
    sys.exit(main())
