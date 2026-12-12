"""Plot a fixed subset of held-out graph comparisons, with independent trial ranges."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def panel(ax, rows, arms):
    for method, kind, label, color in arms:
        selected = sorted(
            (r for r in rows if r["kind"] == kind and r["B_over_" + method + "_median"]),
            key=lambda r: int(r["T"]),
        )
        t = [int(r["T"]) for r in selected]
        mid = [float(r["B_over_" + method + "_median"]) for r in selected]
        lo = [m - float(r["B_over_" + method + "_min"]) for r, m in zip(selected, mid)]
        hi = [float(r["B_over_" + method + "_max"]) - m for r, m in zip(selected, mid)]
        ax.errorbar(
            t,
            mid,
            yerr=[lo, hi],
            color=color,
            marker="o",
            markersize=4,
            capsize=3,
            linewidth=1.4,
            label=label,
        )
    ax.axhline(1, color="#333333", linewidth=1)
    ax.axhline(1.05, color="#555555", linestyle=":", linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Token count")
    ax.set_ylabel("Tuned grouped / candidate")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.18)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workloads", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.workloads.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "graph" and r["clock"] == "wall"]
    plt.rcParams.update(
        {"svg.hashsalt": "phasemoe-heldout", "font.size": 10, "svg.fonttype": "none"}
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    panel(
        axes[0],
        rows,
        [
            ("D", "max", "Same 8 experts", "#ab4a26"),
            ("D", "min", "Least possible overlap", "#2071a1"),
            ("D", "random", "Random", "#37814d"),
        ],
    )
    axes[0].set_title("Direct assignment indexing")
    axes[0].set_xticks([1, 2, 4, 8, 16, 32], labels=["1", "2", "4", "8", "16", "32"])
    panel(axes[1], rows, [("F", "random", "Fused metadata", "#2071a1")])
    axes[1].set_title("Fused metadata on random routes")
    axes[1].set_xticks(
        [1, 4, 16, 64, 256, 1024, 2048], labels=["1", "4", "16", "64", "256", "1k", "2k"]
    )
    fig.savefig(args.output, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
