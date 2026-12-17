"""Draw the matched dispatch map from crossover.csv. Requires matplotlib."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle


def render(directory):
    with (directory / "crossover.csv").open(encoding="utf8") as f:
        source = {
            (r["route"], int(r["t"]), r["geometry"]): r
            for r in csv.DictReader(f)
            if r["scope"] == "scaling"
        }
    ticks = (1, 2, 3, 4, 6, 7, 8, 9)
    labels = (
        "Native grouped vs direct",
        "Builder vs stock Triton",
        "Implicit vs stock Triton",
        "Builder vs automatic",
        "Implicit vs automatic",
    )
    queries = (
        ("matched", "direct", "grouped"),
        ("selected", "shipped", "builder"),
        ("selected", "shipped", "implicit"),
        ("selected", "auto", "builder"),
        ("selected", "auto", "implicit"),
    )
    dark = "#142945"
    pale = "#54637a"
    fig = plt.figure(figsize=(13, 8.1), facecolor="white")
    fig.text(
        0.041, 0.945, "Where grouping pays on Qwen3.5-35B-A3B", size=23, weight="bold", color=dark
    )
    fig.text(
        0.042,
        0.902,
        "H100   /   BF16   /   256 experts   /   top-8   /   Complete MoE block   /   GPU event latency",
        fontsize=12,
        color=pale,
    )
    cmap = LinearSegmentedColormap.from_list(
        "s", ["#a63e20", "#f5dbca", "#f7f8f8", "#b4e0d7", "#006659"]
    )
    norm = Normalize(vmin=-8, vmax=8, clip=True)
    for tag, title, bottom in (
        ("step1", "First decode step   ·   GPU 1", 0.540),
        ("step64", "Decode step 64   ·   GPU 2", 0.193),
    ):
        ax = fig.add_axes([0.253, bottom, 0.705, 0.239])
        ax.set(xlim=(0, 8), ylim=(5, 0))
        ax.axis("off")
        ax.text(-2.4, -0.54, title, weight="bold", fontsize=12, color=dark, ha="left", va="center")
        for i, t in enumerate(ticks):
            control = float(source[tag, t, "matched"]["event_same_path_spread"])
            header = f"T{t}" + (" *" if control > 0.03 else "")
            ax.text(
                i + 0.5, -0.54, header, weight="bold", size=12, color=dark, ha="center", va="center"
            )
            for j, (mode, ref, cand) in enumerate(queries):
                if i == 0:
                    ax.text(
                        -0.13, j + 0.5, labels[j], color=dark, size=11.5, ha="right", va="center"
                    )
                r = source[tag, t, mode]
                base, alt = r["event_" + ref + "_us"], r["event_" + cand + "_us"]
                back, fore, text = "#eef1f5", "#778699", "—"
                if alt and not (tag == "step64" and t == 1):
                    gain = (float(base) / float(alt) - 1) * 100
                    back = cmap(norm(gain))
                    fore = "white" if abs(gain) >= 6.7 else dark
                    text = f"{gain:+.1f}%"
                elif alt:
                    text = "omit"
                ax.add_patch(Rectangle((i + 0.015, j + 0.035), 0.97, 0.93, fc=back, ec="none"))
                ax.text(
                    i + 0.5,
                    j + 0.5,
                    text,
                    ha="center",
                    va="center",
                    size=11.5,
                    color=fore,
                    weight="bold" if text.endswith("%") else "normal",
                )
        ax.axhline(3, linewidth=1, color="#99a7b0")
    fig.text(
        0.042,
        0.132,
        "Green = faster    •    Orange = slower    •    — = ineligible    •    * = same-path spread >3%    •    Late T1 omitted",
        size=11.5,
        color=dark,
        weight="bold",
    )
    fig.text(
        0.042,
        0.082,
        "Speedup = reference / candidate − 1. Each cell uses 15 cases across 5 groups and 3 layers. Color saturates at ±8%.",
        color=pale,
        size=11,
    )
    fig.text(
        0.042,
        0.044,
        "Row 1 uses the same Triton tile. Rows 2–5 use frozen choices. Automatic uses FlashInfer CuTeDSL. T9 reuses requests.",
        color=pale,
        size=11,
    )
    fig.savefig(directory / "crossover.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    render(ap.parse_args().out)
