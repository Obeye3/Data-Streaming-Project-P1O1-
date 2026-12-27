"""Statistics and figure of the depth threshold test, computed only from the CSV files.

Example: python -m src.plot_depth_threshold
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from src.ablation import ABLATION_CSV, DATASETS, DEFAULT, DEPTH_CSV, RESULTS, read_runs
from src.depth_threshold import CONFIGS, OMEGAS, THRESHOLD_CSV
from src.plot_ablation import FIGURES, STYLES, SUMMARY_FIELDS, summarize

REFERENCE = DEFAULT["window_size"]
VALUES = sorted([*OMEGAS, REFERENCE])
CAP_POSITION = len(VALUES) + 0.3


def plot(summary, folder: Path):
    """One panel per dataset: AUC against omega, and the capped model apart on the right."""
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 7))
    for ax, dataset in zip(axes.flat, DATASETS):
        rows = {(r["parameter"], r["value"]): r for r in summary if r["dataset"] == dataset}
        ax.set_title(dataset, fontsize=10)
        if not rows:
            continue
        color, marker, _ = STYLES[dataset]
        points = [rows["default", ""] if w == REFERENCE else rows["window_size", w] for w in VALUES]
        capped = rows["max_depth", 3]
        style = dict(color=color, marker=marker, markersize=6.5, linewidth=1.8, elinewidth=1.1, capsize=3)
        ax.errorbar(range(len(VALUES)), [r["mean_auc"] for r in points], yerr=[r["std_auc"] for r in points], **style)
        ax.errorbar(CAP_POSITION, capped["mean_auc"], yerr=capped["std_auc"], markerfacecolor="white", **style)
        for x, r in [*enumerate(points), (CAP_POSITION, capped)]:
            if r["significant"] == "yes":
                ax.annotate("*", (x, r["mean_auc"] + r["std_auc"]), xytext=(0, 1), textcoords="offset points",
                            ha="center", fontsize=12)
        ax.axvline(VALUES.index(1948) + 0.5, color="#666666", linewidth=1.2, linestyle="--")
        ax.set_xticks([*range(len(VALUES)), CAP_POSITION], [*map(str, VALUES), f"{REFERENCE}\ncapped"], fontsize=8)
        ax.set_xlim(-0.5, CAP_POSITION + 0.6)
        ax.margins(y=0.15)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, -1].axis("off")
    axes[-1, -1].text(0, 0.95, "Dashed line: the depth limit passes 3\n(omega > 1948)\n\n"
                               "Hollow marker: omega = 2048 with the\ndepth limit capped at 3\n\n"
                               "* significant difference from 2048\n(corrected p < 0.05)\n\n"
                               "The vertical scale differs between\npanels. Omega is not to scale.",
                      va="top", fontsize=9, transform=axes[-1, -1].transAxes)
    fig.supxlabel(r"Window size $\omega$", fontsize=10)
    fig.supylabel("ROC AUC (mean ± std over the seeds)", fontsize=10)
    fig.tight_layout()
    for extension, metadata in (("pdf", {"CreationDate": None}), ("png", None)):
        fig.savefig(folder / f"depth_threshold.{extension}", dpi=300, metadata=metadata)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=THRESHOLD_CSV)
    parser.add_argument("--summary", type=Path, default=RESULTS / "depth_threshold_summary.csv")
    parser.add_argument("--figures", type=Path, default=FIGURES)
    args = parser.parse_args()

    # Holm correction over the 5 comparisons of each dataset
    summary = summarize(read_runs(DEPTH_CSV, ABLATION_CSV, args.runs), CONFIGS)
    if not summary:
        raise SystemExit("No dataset has enough complete seeds.")
    with args.summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)

    args.figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    plot(summary, args.figures)
    print(f"{len(summary)} rows written to {args.summary}, 2 files written to {args.figures}")


if __name__ == "__main__":
    main()
