"""Plot the local BF16 expert-path study using paired ratios from reduce.py."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

GEOS = ((2048, 512), (2048, 1024), (3072, 512), (3072, 1024))
TICKS = (1, 2, 3, 4, 6, 7, 8)
ARMS = ("native", "sg", "builder", "implicit")
INK, SUB, LIGHT = "#132d42", "#475f72", "#d7e1e7"
TEAL, BLUE, ORANGE = "#006e63", "#355fc0", "#a84420"


def rows(path):
    with path.open(encoding="utf-8-sig") as fp:
        for r in csv.DictReader(fp):
            if r["run"] not in ("primary", "dimensions") or r["case"] != "late":
                continue
            if r["mode"] not in ("matched", "tuned"):
                continue
            h, i, t = (int(r[k]) for k in ("H", "I", "T"))
            if int(r["E"]) != 256 or ((h, i) == GEOS[0]) != (r["run"] == "primary"):
                raise ValueError("Unexpected geometry")
            yield ((h, i), t, r["mode"]), r


def inputs(base):
    # map.csv supplies eligibility, reuse and the strict overall verdict only.
    info = dict(rows(base / "map.csv"))
    pairs = {}
    for key, p in rows(base / "pairwise.csv"):
        k = (*key, p["reference"], p["candidate"])
        trials = [float(p[f"trial{j}"]) for j in range(5)]
        if k in pairs or key not in info or abs(median(trials) - float(p["event"])) > 1e-8:
            raise ValueError(k)
        pairs[k] = p
    return info, pairs


def draw(results, output):
    info, pairs = inputs(results)
    fig = plt.figure(figsize=(14.6, 10), facecolor="#ffffff")

    def label(x, y, s, size=11.0, color=INK, bold=False, align="left"):
        fig.text(
            x,
            y,
            s,
            va="center",
            ha=align,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
        )

    def line(y):
        fig.add_artist(
            Line2D([0.048, 0.953], [y, y], transform=fig.transFigure, color=LIGHT, linewidth=1.0)
        )

    label(0.048, 0.954, "When does grouping beat direct execution?", 24, bold=True)
    label(
        0.049,
        0.913,
        "RTX 4060 Laptop GPU    /    BF16    /    256 experts    /    top-8    /    Qwen3.5 routing IDs from decode steps 64 and 128",
        12,
        SUB,
    )
    line(0.882)
    label(0.048, 0.844, "A    Tuned strategies vs direct Triton", 16, bold=True)
    label(0.951, 0.844, "Hidden size 2,048   ·   Expert width 512", 11.5, SUB, align="right")

    ax = fig.add_axes([0.239, 0.595, 0.716, 0.185])
    ax.set(xlim=(0, 7), ylim=(4, 0))
    ax.axis("off")
    cmap = LinearSegmentedColormap.from_list(
        "speed", [ORANGE, "#f5d5bf", "#f4f6f7", "#a5dbce", "#005c54"]
    )
    norm = Normalize(-14, 14, clip=True)
    ax.text(-1.86, -0.79, "Executed tokens", fontsize=11, color=SUB, va="center")
    ax.text(-1.86, -0.34, "Reused assignments", fontsize=11, color=SUB, va="center")
    for i, t in enumerate(TICKS):
        key = (GEOS[0], t, "tuned")
        ax.text(
            i + 0.5, -0.79, f"T{t}", ha="center", va="center", color=INK, weight="bold", fontsize=12
        )
        ax.text(
            i + 0.5,
            -0.34,
            f"{float(info[key]['reuse']):.1%}",
            ha="center",
            va="center",
            color=SUB,
            fontsize=10.5,
        )
        for j, (method, name) in enumerate(
            zip(
                ARMS,
                ("Native grouping", "SGLang alignment", "PhaseMoE builder", "Implicit grouping"),
            )
        ):
            if i == 0:
                ax.text(
                    -1.86,
                    j + 0.5,
                    name,
                    fontsize=12,
                    color=INK,
                    va="center",
                    weight="bold" if j >= 2 else "normal",
                )
            eligible = bool(info[key][method + "_us"])
            fill, text, fg, passed = "#eef2f5", "—", "#7a8c99", False
            if eligible:
                p = pairs[(*key, "direct", method)]
                v = 100 * (float(p["event"]) - 1)
                fill, text, passed = cmap(norm(v)), f"{v:+.1f}%", int(p["pass5"]) == 5
                fg = "white" if abs(v) >= 10.0 else INK
            ax.add_patch(
                Rectangle((i + 0.013, j + 0.03), 0.974, 0.94, facecolor=fill, edgecolor="none")
            )
            ax.text(
                i + 0.5,
                j + 0.52,
                text,
                color=fg,
                weight="bold",
                fontsize=12.6,
                va="center",
                ha="center",
            )
            if passed:
                ax.plot(i + 0.871, j + 0.24, "s", color=fg, markersize=5.2)
    label(
        0.049, 0.565, "■  At least 1.05× vs direct in all five trials on both clocks", 11, bold=True
    )
    label(
        0.951,
        0.565,
        "—  Ineligible     ·     Positive values favor the row",
        11,
        SUB,
        align="right",
    )
    line(0.537)
    label(0.048, 0.5, "B    T8 margin over SGLang alignment", 16, bold=True)
    label(
        0.951, 0.5, "Points show medians   ·   Lines span five GPU trials", 11.4, SUB, align="right"
    )
    label(0.049, 0.456, "Hidden × width", 11.2, SUB, bold=True)
    label(0.243, 0.456, "PhaseMoE builder", 12.0, TEAL, bold=True)
    label(0.623, 0.456, "Implicit grouping", 12.0, BLUE, bold=True)
    for j, geo in enumerate(GEOS):
        y = 0.406 - 0.055 * j
        label(0.049, y + 0.006, f"{geo[0]:,} × {geo[1]:,}", 12.5, bold=True)
        label(0.049, y - 0.014, "Primary" if not j else "Shape control", 9.5, SUB)
    for pos, method, shade in ((0.243, "builder", TEAL), (0.623, "implicit", BLUE)):
        ax = fig.add_axes([pos, 0.212, 0.235, 0.22])
        ax.set(
            xlim=(-6.3, 3.0),
            ylim=(3.5, -0.5),
            yticks=[],
            xticks=[-6, -4, -2, 0, 2],
            xticklabels=["−6%", "−4%", "−2%", "0", "+2%"],
        )
        ax.tick_params(axis="x", labelsize=9.8, colors=SUB, length=0, pad=5)
        ax.spines[:].set_visible(False)
        for mark in (-6, -4, -2, 0, 2):
            ax.axvline(
                mark, color=SUB if mark == 0 else LIGHT, lw=1.1 if mark == 0 else 0.7, zorder=0
            )
        for j, geo in enumerate(GEOS):
            for mode, offset in (("matched", -0.151), ("tuned", 0.151)):
                p = pairs[geo, 8, mode, "sg", method]
                v, low, high = (100 * (float(p[x]) - 1) for x in ("event", "low", "high"))
                tuned = mode == "tuned"
                color = shade if tuned else "#657c8d"
                ax.plot(
                    [low, high],
                    [j + offset] * 2,
                    color=color,
                    lw=2.4 if tuned else 1.5,
                    zorder=2,
                    solid_capstyle="round",
                )
                ax.scatter(
                    v,
                    j + offset,
                    s=62 if tuned else 48,
                    color=shade if tuned else "white",
                    edgecolor=color,
                    linewidths=1.6,
                    zorder=3,
                )
                ax.text(
                    1.05,
                    j + offset,
                    f"{v:+.2f}%",
                    transform=ax.get_yaxis_transform(),
                    fontsize=11.1,
                    weight="bold" if tuned else "normal",
                    color=color,
                    va="center",
                )
    label(0.049, 0.158, "○  Matched tile      ●  Tuned per strategy", 11, bold=True)
    winners = sum(
        info[g, 8, m]["decisive"] != "unresolved" for g in GEOS for m in ("matched", "tuned")
    )
    label(
        0.951,
        0.158,
        f"{winners} of 8 T8 cells cleared 1.05× against every ranked alternative in all trials on both clocks.",
        10.8,
        SUB,
        align="right",
    )
    line(0.133)
    label(
        0.049,
        0.101,
        "Speedup = median of five paired GPU event ratios (reference / candidate) − 1. Each trial averages the two step medians first.",
        11.2,
        INK,
    )
    label(
        0.049,
        0.069,
        "Threshold tests use GPU events and synchronized wall time. Timings cover alignment, both expert projections, activation and reduction.",
        10.9,
        SUB,
    )
    label(
        0.049,
        0.039,
        "All shapes use synthetic BF16 weights and activations. SGLang supplies alignment only. Shape controls reuse the same routing IDs.",
        10.9,
        SUB,
    )
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--results", type=Path, default=here / "results")
    parser.add_argument("--out", type=Path, default=here / "local.png")
    args = parser.parse_args()
    draw(args.results, args.out)
