"""Plot paired block timings from measured samples. Run after the CPU reduction."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from .reduce import ROOT, load

COLORS = ["#174D80", "#B64F21", "#207356"]


def overlap():
    rows = load(ROOT / "raw/matched.json.gz")
    fig, ax = plt.subplots(figsize=(8.6, 4.7), layout="constrained")
    for arm, label, color, marker in zip(
        ("tuned_grouped", "tuned_builder", "tuned_owner"),
        ("Native grouped", "Standalone builder", "Implicit owner"),
        COLORS,
        ("s", "^", "o"),
    ):
        series = []
        for level in range(9):
            trials = []
            for r in rows:
                if r["kind"] != f"overlap_{level}":
                    continue
                assert all(c["passed"] for tag in (arm, "tuned_direct") for c in r["checks"][tag])
                samples = r["timing"]["samples_us"]
                x = samples["tuned_direct/graph"]["event"]
                y = samples[arm + "/graph"]["event"]
                trials.append(median(a / b for a, b in zip(x, y)))
            assert len(trials) == 5
            series.append(median(trials))
        ax.plot(range(9), series, label=label, color=color, marker=marker, ms=6, lw=1.9)
    ax.set_title("Two tokens on the trained 64-expert layer", loc="left", fontweight="bold")
    ax.set_xlabel("Experts selected by both tokens (out of eight)")
    ax.set_ylabel("Direct time / method time")
    ax.set_xticks(range(9))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.2f}×"))
    ax.grid(axis="y", alpha=0.25)
    ax.axhline(1, color="#555", ls="--", lw=0.9)
    ax.legend(frameon=False)
    ax.text(
        0,
        -0.21,
        "Synthetic routes  ·  complete CUDA Graph GPU time  ·  median of five groups"
        "  ·  matched 16 × 64 × 64 tiles",
        transform=ax.transAxes,
        fontsize=9,
    )
    fig.savefig(ROOT / "overlap.png", dpi=160)
    plt.close(fig)


def boundaries():
    with (ROOT / "families.csv").open() as f:
        rows = {
            (r["experts"], r["family"]): r
            for r in csv.DictReader(f)
            if r["run"].startswith("confirm_") and r["clock"] == "event"
        }
    families = ["disjoint", "uniform", "moderate", "strong", "identical", "skewed"]
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for i, (e, color) in enumerate(zip((64, 128, 256), COLORS)):
        data = [rows[str(e), k] for k in families]
        values = np.array([float(r["best_native_over_owner"]) for r in data])
        low = np.array([float(r["low"]) for r in data])
        high = np.array([float(r["high"]) for r in data])
        y = np.arange(6) + (i - 1) * 0.21
        ax.errorbar(
            values,
            y,
            xerr=[values - low, high - values],
            color=color,
            fmt="o",
            capsize=2.5,
            lw=1.4,
            ms=5,
            label=f"{e} experts, {e // 32} tokens",
        )
    ax.axvline(1, color="#555", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xticks([1, 1.25, 1.5, 2, 3, 4, 5, 6])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}×"))
    ax.minorticks_off()
    ax.grid(axis="x", alpha=0.22)
    ax.set_yticks(range(6), [x.capitalize() for x in families])
    ax.invert_yaxis()
    ax.set_title(
        "Implicit grouping at each direct-dispatch boundary", loc="left", fontweight="bold"
    )
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_xlabel("Fastest unchanged vLLM / implicit owner, GPU time (log scale)")
    ax.text(
        0,
        -0.2,
        "Synthetic routes and weights  ·  complete CUDA Graph  ·  dots show group medians"
        "  ·  bars span all five groups",
        transform=ax.transAxes,
        fontsize=9,
    )
    fig.savefig(ROOT / "boundaries.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    ROOT = parser.parse_args().root
    overlap()
    boundaries()
