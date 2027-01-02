"""Export stream scores and local AUCs, and render the Figure 7 reproduction."""

import argparse
import hashlib
import pickle
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import matplotlib
import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import roc_auc_score

from prepare_data import INSECTS_DRIFT_POINTS, ROOT, UPSTREAM_REVISION, write_csv
from run_experiment import DIMENSIONS, MODELS, SEEDS


matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, StrMethodFormatter


WINDOW = 5_000
STEP = 10
SOURCE_KEYS = {"oIFOR": "oif", "asdIFOR": "ifasd", "HST": "hst", "RRCF": "rrcf", "LODA": "loda"}
REFERENCE_SHA256 = "bd8121792b909c49efb5162b376fd9dd2fab75a9934f435b42dba1ff1d10495f"
REFERENCE_URL = (
    "https://media.githubusercontent.com/media/ineveLoppiliF/Online-Isolation-Forest/"
    f"{UPSTREAM_REVISION}/experiments/results/non-stationary/kqt/"
    "insects_ae-aegypti-female_cx-quinq-male_ae-albopictus-male/results.pkl"
)
COLORS = {"oIFOR": "#00856B", "asdIFOR": "#CF6018", "HST": "#7857A2", "RRCF": "#2764A0", "LODA": "#AC4277"}


@njit(cache=True, inline="always")
def _prefix_sum(tree, index):
    count = 0
    while index > 0:
        count += tree[index]
        index -= index & -index
    return count


@njit(cache=True, inline="always")
def _update_count(tree, index, increment):
    while index < len(tree):
        tree[index] += increment
        index += index & -index


@njit(cache=True)
def _rolling_auc(labels, ranks, n_ranks, window, step):
    """Maintain twice the Mann–Whitney U statistic, counting ties as half a win."""
    positives = np.zeros(n_ranks + 1, dtype=np.int64)
    negatives = np.zeros_like(positives)
    result = np.full((len(labels) - window) // step + 1, np.nan)
    n_positive = 0
    twice_wins = 0

    for row in range(len(labels)):
        if row >= window:
            old = row - window
            old_rank = ranks[old]
            if labels[old] == 1:
                twice_wins -= _prefix_sum(negatives, old_rank - 1) + _prefix_sum(negatives, old_rank)
                _update_count(positives, old_rank, -1)
                n_positive -= 1
            else:
                twice_wins -= 2 * n_positive - _prefix_sum(positives, old_rank - 1) - _prefix_sum(positives, old_rank)
                _update_count(negatives, old_rank, -1)

        rank = ranks[row]
        if labels[row] == 1:
            twice_wins += _prefix_sum(negatives, rank - 1) + _prefix_sum(negatives, rank)
            _update_count(positives, rank, 1)
            n_positive += 1
        else:
            twice_wins += 2 * n_positive - _prefix_sum(positives, rank - 1) - _prefix_sum(positives, rank)
            _update_count(negatives, rank, 1)

        start = row - window + 1
        if start >= 0 and start % step == 0 and 0 < n_positive < window:
            result[start // step] = twice_wins / (2 * n_positive * (window - n_positive))
    return result


def local_auc(labels, scores, window=WINDOW, step=STEP):
    values, inverse = np.unique(scores, return_inverse=True)
    return _rolling_auc(labels, inverse + 1, len(values), window, step)


class NumpyDataUnpickler(pickle.Unpickler):
    """Read the pinned, checksum-verified NumPy archive with a strict class list."""

    def find_class(self, module, name):
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {"_reconstruct", "scalar"}:
            return getattr(np._core.multiarray, name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return np._core.numeric._frombuffer
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return getattr(np, name)
        raise pickle.UnpicklingError(f"Unsupported pickle class {module}.{name}")


def load_reference(path, labels, centers):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != REFERENCE_SHA256:
            raise ValueError(f"Published reference archive checksum does not match: {path}")
        handle.seek(0)
        archive = NumpyDataUnpickler(handle).load()
    curves = []
    for model in MODELS:
        scores = np.asarray(archive[SOURCE_KEYS[model]]["scores"])
        expected_count = 30 if model == "oIFOR" else 25
        if scores.shape != (expected_count, len(labels)) or not np.isfinite(scores).all():
            raise ValueError(f"Unexpected published scores for {model}")
        auc_curves = np.stack([local_auc(labels, run_scores) for run_scores in scores])
        curves.append(pd.DataFrame({
            "model": model, "archive_runs": len(scores), "sample_center": centers,
            "auc_from_median_score": local_auc(labels, np.median(scores, axis=0)),
            "median_local_auc": np.median(auc_curves, axis=0),
        }))
    return pd.concat(curves, ignore_index=True)


def format_plot(medians, reference, output):
    count = 2 if reference is None else 3
    fig, axes = plt.subplots(1, count, figsize=(4.55 * count, 4.65), sharex=True, sharey=True)
    panels = [
        (medians[medians.features == dimensions], f"{dimensions} features", "3 runs per method", "auc_from_median_score")
        for dimensions in DIMENSIONS
    ]
    if reference is not None:
        panels.append((reference, "Authors’ released scores", "30 oIFOR runs · 25 per baseline", "auc_from_median_score"))

    for ax, (values, title, caption, column) in zip(axes, panels):
        for position in INSECTS_DRIFT_POINTS:
            ax.axvline(position, linewidth=1.0, linestyle=(0, (1.4, 2.4)), color="#63707B", zorder=1)
        for model in MODELS:
            curve = values[values.model == model]
            ax.plot(curve.sample_center, curve[column], color=COLORS[model], linewidth=1.05, zorder=2)
        ax.set_title(title, fontsize=12, loc="left", pad=25, color="#192834", fontweight="bold")
        ax.text(0, 1.025, caption, transform=ax.transAxes, ha="left", va="bottom", color="#4B5966", fontsize=9)
        ax.grid(axis="y", color="#DEE5EB", linewidth=0.65, zorder=0)
        ax.set_xlim(0, 212_514)
        ax.set_ylim(0, 1.01)
        ax.set_xticks([0, 50_000, 100_000, 150_000, 200_000], ["0", "50k", "100k", "150k", "200k"])
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.tick_params(length=0, pad=6, labelsize=9, colors="#4B5966")
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#A2AFBB")
        ax.set_xlabel("Samples processed", fontsize=10, color="#3B4855", labelpad=8)
    axes[0].set_ylabel("Local ROC AUC", fontsize=10, color="#3B4855", labelpad=8)

    fig.subplots_adjust(left=0.066, right=0.984, bottom=0.18, top=0.74, wspace=0.14)
    fig.text(0.066, 0.941, "INSECTS anomaly detection under drift", fontsize=17, weight="bold", color="#192834")
    fig.text(0.066, 0.892, "Centered windows of 5,000 samples", fontsize=10, color="#4B5966")
    legend = [Line2D([0], [0], color=COLORS[model], lw=2, label=model) for model in MODELS]
    legend.append(Line2D([0], [0], color="#63707B", lw=1.4, linestyle=(0, (1.4, 2.4)), label="Drift point"))
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.023), ncol=6, frameon=False, fontsize=9)
    fig.savefig(output / "insects_figure7_reproduction.png", dpi=220, facecolor="white")
    fig.savefig(output / "insects_figure7_reproduction.pdf", facecolor="white")
    plt.close(fig)


def summarize(data, runs, output, archive_path, download_reference):
    output.mkdir(parents=True, exist_ok=True)
    stream = pd.read_csv(data / "insects_10_features.csv.gz", usecols=["id", "y"])
    labels = stream["y"].to_numpy(dtype=np.int8)
    starts = np.arange(0, len(labels) - WINDOW + 1, STEP)
    centers = starts + WINDOW // 2
    anomaly_counts = np.r_[0, np.cumsum(labels)]
    window_anomalies = anomaly_counts[starts + WINDOW] - anomaly_counts[starts]

    score_columns = {"sample_id": stream["id"], "is_anomaly": labels}
    run_summaries = []
    per_run_curves = []
    median_curves = []
    for dimensions in DIMENSIONS:
        for model in MODELS:
            raw_scores = []
            curves = []
            for seed in SEEDS:
                path = runs / f"{model}_{dimensions}_{seed}.npz"
                with np.load(path) as run:
                    scores = run["scores"]
                    elapsed = run["elapsed_seconds"].item()
                if scores.shape != labels.shape or not np.isfinite(scores).all():
                    raise ValueError(f"Wrong scores for {path}")
                auc = local_auc(labels, scores)
                curves.append(auc)
                raw_scores.append(scores)
                score_columns[f"{model}_{dimensions}f_seed{seed}"] = scores
                run_summaries.append({
                    "model": model, "features": dimensions, "seed": seed, "samples": len(labels),
                    "whole_stream_auc": roc_auc_score(labels, scores), "median_local_auc": np.nanmedian(auc),
                    "runtime_seconds": elapsed, "unique_scores": np.unique(scores).size,
                })
                per_run_curves.append(pd.DataFrame({
                    "model": model, "features": dimensions, "seed": seed,
                    "sample_center": centers, "local_roc_auc": auc,
                }))

            median_curves.append(pd.DataFrame({
                "model": model, "features": dimensions, "sample_center": centers,
                "window_start_id": starts, "window_stop_id_exclusive": starts + WINDOW,
                "anomalies_in_window": window_anomalies, "median_local_auc": np.median(curves, axis=0),
                "min_local_auc": np.min(curves, axis=0), "max_local_auc": np.max(curves, axis=0),
                "auc_from_median_score": local_auc(labels, np.median(raw_scores, axis=0)),
            }))

    medians = pd.concat(median_curves, ignore_index=True)
    reference = None
    if archive_path is not None:
        reference = load_reference(archive_path, labels, centers)
    elif download_reference:
        with TemporaryDirectory() as scratch:
            download = Path(scratch) / "results.pkl"
            with urlopen(REFERENCE_URL, timeout=90) as response, download.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            reference = load_reference(download, labels, centers)

    reference_path = output / "insects_released_reference.csv.gz"
    if reference is None and reference_path.is_file():
        reference = pd.read_csv(reference_path)
    if reference is not None:
        write_csv(reference, reference_path, gzip=True)
        paired = medians.merge(reference, on=["model", "sample_center"], suffixes=("", "_archive"), validate="many_to_one")
        # The authors' plotting script takes the median score of each sample over the runs,
        # then computes the local AUC. The report uses this order. The other order is kept as a check.
        comparisons = []
        for aggregation, column in (
            ("auc_of_median_scores", "auc_from_median_score"),
            ("median_of_run_aucs", "median_local_auc"),
        ):
            paired["ours"], paired["archive"] = paired[column], paired[f"{column}_archive"]
            paired["absolute_error"] = (paired.ours - paired.archive).abs()
            table = paired.groupby(["model", "features"], sort=False).agg(
                archive_runs=("archive_runs", "first"),
                median_reproduced_local_auc=("ours", "median"),
                median_archive_local_auc=("archive", "median"),
                mean_absolute_curve_difference=("absolute_error", "mean"),
            ).reset_index()
            table.insert(2, "reproduced_runs", len(SEEDS))
            comparisons.append(table.assign(aggregation=aggregation))
        comparison = pd.concat(comparisons, ignore_index=True)
        write_csv(comparison, output / "insects_reference_comparison.csv")

    write_csv(pd.DataFrame(run_summaries), output / "insects_run_summary.csv")
    write_csv(medians, output / "insects_median_local_auc.csv.gz", gzip=True)
    write_csv(pd.concat(per_run_curves, ignore_index=True), output / "insects_local_auc_by_run.csv.gz", gzip=True)
    write_csv(pd.DataFrame(score_columns), output / "insects_scores.csv.gz", gzip=True)
    format_plot(medians, reference, output)
    print(f"Exported {len(run_summaries)} model fits and {len(centers):,} window centers per fit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    references = parser.add_mutually_exclusive_group()
    references.add_argument("--reference-archive", type=Path)
    references.add_argument("--download-reference", action="store_true")
    args = parser.parse_args()
    summarize(args.data, args.runs, args.out, args.reference_archive, args.download_reference)
