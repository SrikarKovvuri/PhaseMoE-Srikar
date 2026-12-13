"""Render matched E=32 occupancy sweeps from the held-out GPU run on CPU."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

HERE = Path(__file__).resolve().parent
OCCUPANCIES = (15, 16, 17, 18)
PANELS = (
    (
        "Isolated down projection",
        "down",
        (("fixed16", "PhaseMoE fixed BM16"), ("vllm", "vLLM retuned")),
    ),
    (
        "Complete expert block",
        "block",
        (("public_prior", "Public vLLM prior"), ("public", "Public vLLM retuned")),
    ),
)


def load_points(path):
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    if data["kind"] != "occupancy cliff confirm" or data["status"] != "complete":
        raise ValueError("A completed occupancy-cliff confirmation record is required")
    points = {}
    for row in data["rows"]:
        if row["e"] != 32 or "15" not in row["shapes"]:
            continue
        for m in OCCUPANCIES:
            for _, scope, arms in PANELS:
                for arm, _ in arms:
                    key = (scope, arm, m, row["seed"])
                    if key in points:
                        raise ValueError(f"Duplicate measurement for {key}")
                    samples = row["timing"]["samples_us"][f"{m}/{scope}/{arm}/graph"]["event"]
                    points[key] = median(samples)
    seeds = sorted({key[-1] for key in points})
    if len(seeds) != 5 or len(points) != 5 * 4 * len(OCCUPANCIES):
        raise ValueError("Expected five complete matched seeds at E=32")
    return points, seeds


def figure(points, seeds):
    fig = Figure(figsize=(10, 4.9), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.083, right=0.98, bottom=0.27, top=0.79, wspace=0.22)
    styles = (("#a1481a", "s", -0.045), ("#007581", "o", 0.045))
    for ax, (title, scope, arms) in zip(axes, PANELS):
        ax.axvline(16.5, color="#9aa7ad", linewidth=0.9, linestyle=(0, (3, 4)), zorder=0)
        for (arm, label), (color, marker, offset) in zip(arms, styles):
            low, mid, high = [], [], []
            for m in OCCUPANCIES:
                values = [points[scope, arm, m, seed] for seed in seeds]
                center = median(values)
                low.append(center - min(values))
                mid.append(center)
                high.append(max(values) - center)
            ax.errorbar(
                [m + offset for m in OCCUPANCIES],
                mid,
                yerr=[low, high],
                color=color,
                marker=marker,
                markersize=5,
                linewidth=1.4,
                elinewidth=1.0,
                capsize=3,
                label=label,
                zorder=3,
            )
        ax.set_title(title, loc="left", pad=28, fontsize=12, weight="bold")
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.005),
            ncols=2,
            frameon=False,
            fontsize=8,
            handlelength=1.4,
            columnspacing=1.5,
            borderaxespad=0,
        )
        ax.grid(axis="y", color="#dae1e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xticks(OCCUPANCIES)
        ax.set_xlim(14.75, 18.25)
        ax.margins(y=0.12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#778b95")
        ax.tick_params(colors="#32434b", labelsize=9, length=0, pad=5)
        ax.set_xlabel("Assignments per active expert", labelpad=7)
    axes[0].set_ylabel("CUDA Graph event latency (µs)", labelpad=7)
    fig.text(
        0.083,
        0.078,
        "32 active experts, balanced top-8 routing on RTX 4060 Laptop. "
        "M = 15, 16, 17, 18 corresponds to T = 60, 64, 68, 72.\n"
        "Points are medians of five seed medians. Whiskers span trial minima and maxima. "
        "The dashed line marks the BM16 row boundary.",
        ha="left",
        va="center",
        fontsize=8.7,
        color="#344a54",
        linespacing=1.6,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE / "raw/confirm.json.gz")
    parser.add_argument("--output", type=Path, default=HERE / "results/cliff.svg")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "phasemoe-e32-cliff"}):
        figure(*load_points(args.raw)).savefig(
            args.output, format="svg", metadata={"Date": None, "Title": "Expert occupancy at E=32"}
        )
    # Matplotlib leaves trailing spaces in multiline SVG path coordinates.
    lines = args.output.read_text(encoding="utf-8").splitlines()
    args.output.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
