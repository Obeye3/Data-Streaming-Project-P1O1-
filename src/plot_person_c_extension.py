"""Plot the centered local AUC curves of the four forest settings."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

from src.prepare_data import INSECTS_DRIFT, SYNTHETIC_DRIFT


matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
STYLES = {
    "default": ("Default", "#52667D", "-"),
    "short": ("Short window", "#247B66", "--"),
    "long": ("Long window", "#CF6C26", "-."),
    "mixed": ("Mixed windows", "#2459A9", "-"),
}
STREAMS = (
    ("insects", "INSECTS (33 features)", 212_514, INSECTS_DRIFT),
    ("synthetic_drift", "Synthetic abrupt drift", 30_000, (SYNTHETIC_DRIFT,)),
)


def plot(source, output):
    curves = pd.read_csv(source)
    streams = [stream for stream in STREAMS if stream[0] in set(curves.dataset)]
    fig, axes = plt.subplots(1, len(streams), figsize=(6.1 * len(streams), 4.65), sharey=True, squeeze=False)
    low = max(0, min(0.9, int(curves.median_auc.min() * 10) / 10 - 0.05))
    for ax, (dataset, title, size, drift_points) in zip(axes[0], streams):
        for point in drift_points:
            ax.axvline(point, color="#727F8B", linewidth=0.9, linestyle=":", zorder=1)
        for setting, (label, color, line) in STYLES.items():
            values = curves[(curves.dataset == dataset) & (curves.setting == setting)]
            ax.plot(values.sample_center, values.median_auc, color=color, linestyle=line,
                    linewidth=2.0 if setting == "mixed" else 1.15, zorder=3 if setting == "mixed" else 2)
        ax.set_xlim(0, size)
        ax.set_ylim(low, 1.015)
        ax.set_title(title, loc="left", fontsize=12, color="#162B3D", weight="bold", pad=9)
        ax.set_xlabel("Sample position", color="#42536A")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "0" if value == 0 else f"{value / 1000:g}k"))
        ax.grid(axis="y", color="#E0E7EE", linewidth=0.8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9DAEBE")
        ax.tick_params(length=0, pad=5, labelsize=9, colors="#42536A")
    axes[0, 0].set_ylabel("ROC AUC", color="#42536A")
    fig.subplots_adjust(left=0.075, right=0.978, bottom=0.15, top=0.73, wspace=0.14)
    fig.text(0.075, 0.923, "Anomaly detection around drift", fontsize=17, weight="bold", color="#162B3D")
    fig.text(0.075, 0.858, "Median local ROC AUC across seeds in 5,000-sample centered windows",
             fontsize=10, color="#42536A")
    legend = [Line2D([0], [0], color=color, linestyle=line, lw=2, label=label)
              for label, color, line in STYLES.values()]
    legend.append(Line2D([0], [0], color="#727F8B", linestyle=":", lw=1.5, label="Known drift"))
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=5, frameon=False, fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results" / "person_c" / "extension_local_auc.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "person_c_extension_drift.png")
    args = parser.parse_args()
    plot(args.source, args.out)
