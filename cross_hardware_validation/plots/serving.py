"""Plot Phase 2B streaming results from the per-GPU serving reducers (CPU only).

From the repository root, run python -m cross_hardware_validation.plots.serving.
Use --results and --out to render another study without touching the source data.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#172B40", "#485E70", "#DFE6EB"
TEAL, GOLD = "#007D74", "#B05B18"
ARMS = {
    "stock": ("Stock vLLM (auto)", "#465D78"),
    "tuned": ("Tuned control", "#DF9B40"),
    "minimal": ("B · Native grouping", "#7865A9"),
    "phase": ("Selected path", TEAL),
    "D": ("D · Implicit grouping", "#377E65"),
}
SHAPES = {
    "t1": ("1 token", "#465D78"),
    "t2": ("2 tokens", TEAL),
    "t3_8": ("3–8 tokens", "#8DBACE"),
    "larger": ("9+ tokens", "#DDA354"),
}
PATHS = {
    "B": "Native grouping",
    "C": "Standalone builder",
    "D": "Implicit grouping",
    "E": "Integrated router",
}
CONCURRENCY = (1, 2, 4, 8)


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


class Study:
    def __init__(self, root):
        self.gpu = root.parent.name.upper()
        info = json.loads((root / "session.json").read_text(encoding="utf8"))
        self.primary = info["primary"]
        self.controlled = info["selection"].get("controlled", False)
        code = "B" if self.primary == "minimal" else info["selection"]["candidate"]
        if self.primary == "D":
            code = "D"
        name = PATHS[code]
        if self.gpu == "L40S" and code == "E":
            name += " (failed long check)"
        if self.primary == "minimal":
            name = f"Grouped ({info['minimal_geometry']})"
        self.label = f"{self.gpu}   /   {code} · {name}"
        if self.controlled:
            self.label += "   /   Forced Triton"
        self.trials = [
            r
            for r in rows(root / "trials.csv")
            if r["family"] == "decode" and r["verified"] == "True" and not int(r["failures"])
        ]
        self.coverage = [r for r in rows(root / "coverage.csv") if r["variant"] == self.primary]
        self.ratios = self.paired(root / "ratios.csv")
        self.transfer = self.paired(root / "transfer.csv")

    def paired(self, path):
        return {
            (int(r["concurrency"]), r["baseline"]): r
            for r in rows(path)
            if r["variant"] == self.primary
            and r["family"] == "decode"
            and r["baseline"] in ("stock", "tuned")
        }


def layout(title, subtitle, handles, nrows, ncols, height, width=13, heading_space=0):
    # Allocate title, legend and footer in inches so one and two GPU runs have equal type.
    total = 1.9 + nrows * height + heading_space
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, total), squeeze=False)
    fig.subplots_adjust(
        left=0.083,
        right=0.97,
        bottom=0.85 / total,
        top=1 - (1.55 + heading_space) / total,
        wspace=0.23,
        hspace=0.48,
    )
    fig.text(0.035, 1 - 0.34 / total, title, fontsize=18, weight="bold")
    fig.text(0.035, 1 - 0.61 / total, subtitle, color=MUTED, fontsize=11)
    fig.legend(
        handles=handles,
        bbox_to_anchor=(0.035, 1 - 0.91 / total),
        loc="center left",
        ncol=len(handles),
        borderaxespad=0,
        frameon=False,
        fontsize=11,
        handlelength=1.4,
    )
    return fig, axes


def save(fig, dest, footer):
    fig.text(0.035, 0.17 / fig.get_figheight(), footer, color=MUTED, fontsize=10)
    fig.savefig(dest, dpi=175)
    plt.close(fig)
    print(dest)


def key(items):
    return [Patch(color=color, label=label) for label, color in items]


def performance(studies, out):
    arms = [a for a in ARMS if any(r["variant"] == a for s in studies for r in s.trials)]
    fig, axes = layout(
        "Full-model OLMoE serving",
        "Independent short prompts, 256 generated tokens per request. "
        "Bars show trial means and whiskers span the observed range.",
        key(ARMS[a] for a in arms),
        len(studies),
        3,
        3.25,
        14,
        heading_space=0.46,
    )
    metrics = [
        ("tok_s", "Output tokens / s"),
        ("itl_p50_ms", "Median inter-token latency (ms)"),
        ("itl_p95_ms", "P95 inter-token latency (ms)"),
    ]
    for i, s in enumerate(studies):
        row_arms = [a for a in arms if any(r["variant"] == a for r in s.trials)]
        width = 0.78 / len(row_arms)
        for ax, (metric, label) in zip(axes[i], metrics):
            ax.set_title(label, loc="left", pad=9, weight="bold")
            ax.grid(axis="y", color=GRID)
            ax.set_xticks(range(4), [f"C{c}" for c in CONCURRENCY])
            for j, a in enumerate(row_arms):
                for x, c in enumerate(CONCURRENCY):
                    values = [
                        float(r[metric])
                        for r in s.trials
                        if r["variant"] == a and int(r["concurrency"]) == c
                    ]
                    if not values:
                        continue
                    center = x + (j - (len(row_arms) - 1) / 2) * width
                    ax.bar(center, mean(values), width * 0.9, color=ARMS[a][1])
                    if len(values) > 1:
                        ax.vlines(center, min(values), max(values), color=INK, lw=1.5)
                        ax.hlines(
                            [min(values), max(values)],
                            center - width * 0.18,
                            center + width * 0.18,
                            color=INK,
                            lw=1.3,
                        )
            ax.set_ylim(bottom=0)
        axes[i, 0].text(
            0, 1.25, s.label, transform=axes[i, 0].transAxes, fontsize=13, weight="bold", color=TEAL
        )
    for col in axes.T:
        top = max(ax.get_ylim()[1] for ax in col)
        for ax in col:
            ax.set_ylim(0, top * 1.04)
    save(
        fig,
        out / "serving.png",
        "C is client concurrency. Latencies use local token deliveries. "
        "Each trial contributes one median and one 95th percentile.",
    )


def coverage(studies, out):
    fig, axes = layout(
        "Executed MoE shapes and optimization activation",
        "Separate diagnostic replays of the primary path. Each call counts one MoE layer, "
        "including prefill and padded executions.",
        key(SHAPES.values()),
        1,
        len(studies),
        4.65,
        13 if len(studies) > 1 else 11,
    )
    fig.subplots_adjust(left=0.115 if len(studies) > 1 else 0.16, wspace=0.32)
    for ax, s in zip(axes[0], studies):
        ax.set_title(s.label, fontsize=12, loc="left", weight="bold", pad=14)
        ax.set_xlim(0, 146)
        ax.set_ylim(len(s.coverage) - 0.45, -1.15)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.vlines([0, 25, 50, 75, 100], -0.5, len(s.coverage) - 0.5, color=GRID, lw=0.8, zorder=0)
        ax.text(0, -0.74, "Share by executed tokens", color=MUTED)
        ax.text(104, -0.74, "Activated", color=MUTED)
        ax.text(145, -0.74, "Calls", color=MUTED, ha="right")
        labels = []
        for i, r in enumerate(s.coverage):
            labels.append(f"{r['family'].title()}   C{r['concurrency']}")
            n = int(r["invocations"])
            assert n and sum(int(r[k]) for k in SHAPES) == n
            left = 0
            for k, (_, color) in SHAPES.items():
                share = 100 * int(r[k]) / n
                ax.barh(i, share, left=left, color=color, height=0.61)
                if share >= 19:
                    ax.text(
                        left + share / 2,
                        i,
                        f"{share:.1f}%",
                        va="center",
                        ha="center",
                        color="white" if k in ("t1", "t2") else INK,
                        fontsize=10,
                    )
                left += share
            active = int(r["activated"]) / n
            ax.barh(i, 22 * active, left=104, height=0.61, color="#D1F2EA")
            ax.text(
                115,
                i,
                f"{active:.1%}",
                va="center",
                ha="center",
                weight="bold",
                color=TEAL if active else MUTED,
            )
            ax.text(145, i, f"{n:,}", va="center", ha="right")
        ax.set_yticks(range(len(labels)), labels)
    save(
        fig,
        out / "coverage.png",
        "C is client concurrency. Activation is the share of calls that ran the optimization.",
    )


def transfer(studies, out):
    predicted = any(s.transfer for s in studies)
    handles = [
        Line2D([], [], color=TEAL, marker="o", lw=2, label="Measured median and trial range")
    ]
    if predicted:
        handles.append(
            Line2D([], [], color=GOLD, marker="D", ls="", label="Model-forward estimate")
        )
    fig, axes = layout(
        "Throughput change versus each baseline",
        "Short prompts at client concurrency C. Positive values mean more tokens per second.",
        handles,
        1,
        len(studies),
        3.9,
        13 if len(studies) > 1 else 11,
    )
    fig.subplots_adjust(left=0.13 if len(studies) > 1 else 0.17, wspace=0.55)
    limits = [-1, 1]
    for ax, s in zip(axes[0], studies):
        ax.set_title(s.label, fontsize=12, loc="left", weight="bold", pad=14)
        ax.grid(axis="x", color=GRID)
        ax.axvline(0, color=INK, lw=1)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
        labels = []
        for i, pair in enumerate(sorted(s.ratios)):
            c, baseline = pair
            labels.append(f"C{c}   vs {baseline}")
            row = s.ratios[pair]
            actual, low, high = [
                100 * (float(row[k]) - 1) for k in ("tok_s", "tok_s_min", "tok_s_max")
            ]
            limits.extend([low, high])
            ax.hlines(i, low, high, lw=2, color=TEAL)
            ax.scatter(actual, i, s=75, color=TEAL, zorder=3)
            if pair in s.transfer:
                estimate = 100 * (float(s.transfer[pair]["predicted"]) - 1)
                limits.append(estimate)
                ax.scatter(estimate, i - 0.18, marker="D", color=GOLD, s=52, zorder=4)
            ax.text(
                1.02,
                i,
                f"{actual:+.1f}%",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                weight="bold",
            )
        ax.set_ylim(len(labels) - 0.45, -0.65)
        ax.set_yticks(range(len(labels)), labels)
    pad = 0.08 * (max(limits) - min(limits))
    for ax in axes[0]:
        ax.set_xlim(min(limits) - pad, max(limits) + pad)
    fig.subplots_adjust(right=0.905)
    note = (
        "Estimates use the eligible share of forward time and T2 block speedup. "
        "Missing estimates lack a matched comparison."
        if predicted
        else "No matched estimate was available. Points show median paired throughput change."
    )
    save(fig, out / "transfer.png", note)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "plots")
    args = p.parse_args()
    paths = [args.results / name / "serving" for name in ("l40s", "h100")]
    studies = [Study(path) for path in paths if (path / "trials.csv").exists()]
    if not studies:
        p.error("Run the serving reducers first. No trials.csv found.")
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            **{f"axes.spines.{s}": False for s in ("left", "bottom", "right", "top")},
        }
    ):
        for plot, field in ((performance, "trials"), (coverage, "coverage"), (transfer, "ratios")):
            usable = [s for s in studies if getattr(s, field)]
            if usable:
                plot(usable, args.out)
            else:
                print(f"Skipping {plot.__name__}. No {field} data available.")


if __name__ == "__main__":
    main()
