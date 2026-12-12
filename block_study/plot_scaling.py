"""Plot the archived grouped down-projection CUDA Graph event medians on CPU."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
EXPERTS = (8, 16, 24, 32, 48, 64)
ROWS = (1, 2, 4, 8, 15, 16, 17, 31, 32, 33, 64)
SEEDS = (0, 11, 22)


def read_trials(path):
    trials = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["stage"] != "down" or row["shape"] != "balanced":
                continue
            key = (int(row["E"]), int(row["mean_M"]), int(row["seed"]))
            if key in trials:
                raise ValueError(f"Duplicate measurement for {key}")
            trials[key] = float(row["graph_gpu_us"]) / 1000
    return trials


def draw_range(ax, positions, settings, trials, color):
    low, mid, high = [], [], []
    for experts, assignments in settings:
        sample = [trials[experts, assignments, seed] for seed in SEEDS]
        center = median(sample)
        low.append(center - min(sample))
        mid.append(center)
        high.append(max(sample) - center)
    ax.errorbar(
        positions, mid, yerr=[low, high], fmt="o", color=color, markersize=5.5,
        ecolor=color, elinewidth=1.2, capsize=3, capthick=1.2, zorder=3,
    )


def figure(trials):
    fig = Figure(figsize=(10, 4.3), facecolor="white")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": (1, 1.32)})
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.26, top=0.83, wspace=0.23)

    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#78909c")
        ax.tick_params(length=0, pad=5, colors="#263740", labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#dce4e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
    left.set_title("One assignment per expert", loc="left", weight="bold", pad=10)
    left.set_xlabel("Active experts", labelpad=8)
    left.set_ylabel("Down-projection latency (ms)", labelpad=7)
    left.set_xticks(EXPERTS)
    left.set_xlim(3, 69)
    draw_range(left, EXPERTS, [(e, 1) for e in EXPERTS], trials, "#007782")
    left.set_ylim(0, max(trials[e, 1, s] for e in EXPERTS for s in SEEDS) * 1.12)

    right.set_title("32 active experts", loc="left", weight="bold", pad=10)
    right.set_xlabel("Assignments per expert (tested settings)", labelpad=8)
    positions = range(len(ROWS))
    right.set_xticks(positions, labels=ROWS)
    right.set_xlim(-0.5, len(ROWS) - 0.5)
    draw_range(right, positions, [(32, m) for m in ROWS], trials, "#a4421a")
    right.set_ylim(0, max(trials[32, m, s] for m in ROWS for s in SEEDS) * 1.22)
    groups = ((0, 5, "1 tile"), (6, 8, "2 tiles"), (9, 9, "3 tiles"), (10, 10, "4 tiles"))
    for lo, hi, title in groups:
        if lo:
            right.axvline(lo - 0.5, color="#a9b7bb", linestyle="--", linewidth=0.8)
        right.text(
            (lo + hi) / 2, 0.97, title, transform=right.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color="#52646b",
        )
    fig.text(
        0.085, 0.075,
        "Balanced OLMoE routes  ·  RTX 4060 Laptop  ·  CUDA Graph event timing\n"
        "Points mark the median of three trial medians. Whiskers span their range.",
        ha="left", va="center", fontsize=9, color="#40525a", linespacing=1.5,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "scaling.csv")
    parser.add_argument("--output", type=Path, default=HERE / "scaling.svg")
    args = parser.parse_args()
    with mpl.rc_context({"svg.hashsalt": "phasemoe-scaling", "svg.fonttype": "none"}):
        figure(read_trials(args.input)).savefig(
            args.output, format="svg", metadata={"Date": None, "Title": "Grouped down scaling"}
        )
