"""Statistics and figures of the ablation, computed only from the CSV files.

Example: python -m src.plot_ablation
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from src.ablation import ABLATION_CSV, CONFIGS, DATASETS, DEFAULT, DEPTH_CSV, GRID, RESULTS, read_runs, run_key
from src.seeds import SEEDS

FIGURES = RESULTS.parent / "figures"
SUMMARY_FIELDS = ["dataset", "parameter", "value", "n_seeds", "mean_auc", "std_auc",
                  "mean_diff", "std_diff", "seeds_higher", "p_value", "p_holm", "significant"]
ALPHA = 0.05

# file name and axis label of each hyperparameter
LABELS = {
    "max_leaf_samples": ("eta", r"Maximum leaf samples $\eta$"),
    "window_size": ("omega", r"Window size $\omega$"),
    "num_trees": ("num_trees", r"Number of trees $\tau$"),
    "paper_depth": ("paper_depth", "Logarithm base in the depth formula"),
}
# colour, marker and line style: the datasets stay distinct in black and white
STYLES = {
    "annthyroid": ("#257de0", "o", "-"),
    "satellite": ("#f47230", "s", "--"),
    "mammography": ("#00b894", "^", "-."),
    "shuttle": ("#f2a600", "D", ":"),
    "smtp": ("#6a4ce2", "v", (0, (5, 1, 1, 1, 1, 1))),
}


def holm(p_values):
    """Holm correction of a family of p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    corrected = np.empty_like(p)
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return corrected


def summarize(runs, configs=CONFIGS):
    """One row per dataset and configuration. Every test is paired over the seeds, against the default.

    configs starts with the default. Each other configuration changes one hyperparameter.
    """
    auc = {}
    for key, value, _ in runs:
        if key in auc:
            raise ValueError(f"duplicate run: {key}")
        auc[key] = value

    rows = []
    for dataset in DATASETS:
        # only the seeds available for all configurations, so that every mean uses the same seeds
        seeds = [s for s in SEEDS if all(run_key(dataset, s, c) in auc for c in configs)]
        if len(seeds) < len(SEEDS):
            print(f"WARNING: {dataset} has {len(seeds)} complete seeds instead of {len(SEEDS)}")
        if len(seeds) < 2:
            continue
        values = [np.array([auc[run_key(dataset, s, c)] for s in seeds]) for c in configs]
        default = values[0]
        p_values = [wilcoxon(v, default).pvalue for v in values[1:]]
        tests = [("",) * 6] + [
            (round((v - default).mean(), 6), round((v - default).std(ddof=1), 6), int((v > default).sum()),
             f"{p:.4g}", f"{q:.4g}", "yes" if q < ALPHA else "no")
            for v, p, q in zip(values[1:], p_values, holm(p_values))]
        for config, v, test in zip(configs, values, tests):
            (name, value), = config.items()
            if config == configs[0]:
                name, value = "default", ""
            rows.append([dataset, name, value, len(seeds), round(v.mean(), 6), round(v.std(ddof=1), 6), *test])
    return [dict(zip(SUMMARY_FIELDS, row)) for row in rows]


def plot(parameter: str, summary, folder: Path):
    """Mean AUC and standard deviation against one hyperparameter, one line per dataset."""
    file_name, label = LABELS[parameter]
    values = sorted({DEFAULT[parameter], *GRID[parameter]})
    if parameter == "paper_depth":
        ticks = ["4 (authors' code, default)", "2 (paper)"]
    else:
        ticks = [f"{v}\n(default)" if v == DEFAULT[parameter] else str(v) for v in values]

    fig, ax = plt.subplots(figsize=(6.3, 4))
    for i, dataset in enumerate(DATASETS):
        rows = {r["value"] if r["parameter"] == parameter else DEFAULT[parameter]: r
                for r in summary if r["dataset"] == dataset and r["parameter"] in (parameter, "default")}
        if not rows:
            continue
        color, marker, line = STYLES[dataset]
        # the tested values double at each step, so equal spacing is a log scale; the shift separates the bars
        x = np.arange(len(values)) + 0.05 * (i - 2)
        bars = ax.errorbar(x, [rows[v]["mean_auc"] for v in values], yerr=[rows[v]["std_auc"] for v in values],
                           label=dataset, color=color, marker=marker, linestyle=line, linewidth=1.8,
                           markersize=6.5, markeredgecolor="white", markeredgewidth=0.6, elinewidth=1.1, capsize=3)
        for part in bars[2]:
            part.set_alpha(0.75)
    ax.set_xticks(range(len(values)), ticks)
    ax.set_xlim(-0.35, len(values) - 0.65)
    # same vertical scale in all figures
    ax.set_ylim(min(r["mean_auc"] - r["std_auc"] for r in summary) - 0.02,
                max(r["mean_auc"] + r["std_auc"] for r in summary) + 0.02)
    ax.set_xlabel(label)
    ax.set_ylabel("ROC AUC (mean ± std over the seeds)")
    ax.grid(axis="y", color="#e3e3e3", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="upper center", ncols=len(DATASETS), frameon=False, fontsize=9, handlelength=2.4,
               columnspacing=1)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for extension, metadata in (("pdf", {"CreationDate": None}), ("png", None)):
        fig.savefig(folder / f"ablation_{file_name}.{extension}", dpi=300, metadata=metadata)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", type=Path, default=ABLATION_CSV)
    parser.add_argument("--summary", type=Path, default=RESULTS / "ablation_summary.csv")
    parser.add_argument("--figures", type=Path, default=FIGURES)
    args = parser.parse_args()

    summary = summarize(read_runs(DEPTH_CSV, args.ablation))
    if not summary:
        raise SystemExit("No dataset has enough complete seeds.")
    with args.summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)

    args.figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    for parameter in GRID:
        plot(parameter, summary, args.figures)
    print(f"{len(summary)} rows written to {args.summary}, {2 * len(GRID)} files written to {args.figures}")


if __name__ == "__main__":
    main()
