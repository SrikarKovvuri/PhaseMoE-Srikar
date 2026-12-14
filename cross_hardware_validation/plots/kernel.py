"""Draw complete-block comparisons from archived medians without GPU dependencies."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = {"B": "Grouped", "C": "Builder", "D": "Implicit", "E": "Integrated"}
OLD = dict(B="tuned_grouped", C="tuned_builder", D="tuned_owner", E="tuned_D_parallel")
REAL = ("real_t2", "real_t2_shared", "real_t2_disjoint")
SHAPES = ("e64_t2", "e128_t4", "e256_t8")
OVERLAP = tuple(f"overlap_{j}" for j in range(9))
INK, DIM, GRID = "#152D42", "#486174", "#D3DEE4"
TEAL, RUST = "#067864", "#A14121"
LINES = ("#BF602F", "#3975B1", "#087361", "#7451A2")


def point(gpu, control, label, arm, n, base, latency):
    return dict(
        gpu=gpu,
        control=control,
        workload=label,
        arm=arm,
        cases=n,
        baseline_us=base,
        latency_us=latency,
        speedup=base / latency,
        latency_change_percent=(latency / base - 1) * 100,
    )


def historical():
    groups = defaultdict(list)
    path = ROOT.parent / "implicit_grouping/results/pairs.csv"
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["clock"] != "event":
                continue
            run, family = r["run"], r["family"]
            if run == "real" and family.startswith(("templated_", "varied_")):
                groups[REAL[0]].append(r)
                groups[REAL[1] if int(r["duplicates"]) else REAL[2]].append(r)
            if run == "matched":
                groups[family].append(r)
            if run.startswith("uniform_e") and 301 <= int(r["group"]) <= 325:
                groups[f"e{r['experts']}_t{r['tokens']}_uniform"].append(r)
            if (
                run.startswith("confirm_e")
                and family == "disjoint"
                and 201 <= int(r["group"]) <= 203
            ):
                groups[f"e{r['experts']}_t{r['tokens']}_disjoint"].append(r)
    assert len(groups[REAL[0]]) == 60 and all(len(groups[k]) == 5 for k in OVERLAP)
    for label, rows in groups.items():
        base = mean(float(r["best_native"]) for r in rows)
        for arm, old in OLD.items():
            if all(r.get(old) for r in rows):
                latency = mean(float(r[old]) for r in rows)
                yield point(
                    "RTX 4060 Laptop", "Phase 1.5 Triton", label, arm, len(rows), base, latency
                )


def current(device):
    path = ROOT / "results" / device / "kernel"
    selections = {f.stem: json.loads(f.read_text()) for f in path.glob("selection*.json")}
    if any(s["smoke"] for s in selections.values()):
        raise ValueError("Smoke numbers cannot be used for hardware comparisons")
    wanted = {*REAL, *OVERLAP, *(f"{s}_{f}" for s in SHAPES for f in ("uniform", "disjoint"))}
    with (path / "summary.csv").open() as f:
        for r in csv.DictReader(f):
            if r["workload"] not in wanted or r["clock"] != "event" or r["arm"] not in METHODS:
                continue
            if r["correct"] != "True" or not r["latency_us"]:
                continue
            shape = r["workload"].rsplit("_", 1)[0]
            selection = selections["selection_" + shape if shape in SHAPES else "selection"]
            controls = []
            if selection["controlled"]:
                if r["production_us"]:
                    controls.append((selection["backend"], r["production_us"]))
                controls.append(("Forced Triton", r["baseline_us"]))
            else:
                controls.append(("Triton", r["production_us"]))
            for name, us in controls:
                yield point(
                    device.upper(),
                    name,
                    r["workload"],
                    r["arm"],
                    int(r["cases"]),
                    float(us),
                    float(r["latency_us"]),
                )


def make_summary(records):
    out = defaultdict(dict)
    for r in records:
        key = (r["gpu"], r["control"])
        assert (r["workload"], r["arm"]) not in out[key]
        out[key][r["workload"], r["arm"]] = r
    return out


def heading(fig, title, note):
    height = fig.get_figheight()
    for text, y, size, color, weight in [
        ("PHASEMOE     /     COMPLETE BLOCKS     /     BF16", 0.21, 9, TEAL, "bold"),
        (title, 0.52, 19, INK, "bold"),
        (note, 0.87, 10, DIM, "normal"),
    ]:
        fig.text(0.035, 1 - y / height, text, fontsize=size, va="top", weight=weight, color=color)


def finish(fig, out, name, note):
    fig.text(0.035, 0.19 / fig.get_figheight(), note, color=DIM, fontsize=9, va="bottom")
    fig.savefig(out / f"kernel_{name}.png", dpi=160, facecolor="white")
    plt.close(fig)


def fill(value):
    """Diverge in log latency space so opposite ratios have equal intensity."""
    import math

    weight = min(abs(math.log(value)) / math.log(1.15), 1.0)
    a = mpl.colors.to_rgb("#F0F4F6")
    b = mpl.colors.to_rgb(TEAL if value > 1 else RUST)
    return tuple((1 - weight) * i + weight * j for i, j in zip(a, b)), (
        "white" if weight > 0.70 else INK
    )


def cell(ax, x, y, entry, change=False):
    if entry:
        speed = entry["speedup"]
        text = f"{entry['latency_change_percent']:+.2f}%" if change else f"{speed:.3f}×"
        face, color = fill(speed)
    else:
        face, color, text = "#F4F6F8", DIM, "–"
    ax.add_patch(Rectangle((x + 0.02, y + 0.03), 0.96, 0.94, facecolor=face, edgecolor="none"))
    ax.text(
        x + 0.5, y + 0.5, text, color=color, weight="bold", ha="center", va="center", fontsize=10
    )


def matrix(data, out, synthetic):
    prefix = SHAPES if synthetic else REAL
    data = {k: v for k, v in data.items() if any(w.startswith(prefix) for w, _ in v)}
    if not data:
        return
    rows = len(data) * 3
    height = 2.55 + 0.42 * rows
    fig = plt.figure(figsize=(13.8, height))
    if synthetic:
        title = "Uniform routing and the cost of disjoint routes"
        desc = (
            "Synthetic BF16 experts. Each shape uses 25 independent uniform draws and three "
            "disjoint controls. Green means faster in both panels."
        )
        columns = [("Uniform  /  speedup", "uniform"), ("Disjoint  /  latency change", "disjoint")]
        labels = (
            "64 experts    ·    2 tokens",
            "128 experts  ·    4 tokens",
            "256 experts  ·    8 tokens",
        )
        span, width = 3.25, 6.25
    else:
        title = "Two-token speedup on pretrained OLMoE"
        desc = (
            "60 cases per GPU across two prompt cohorts, prefill and decode, and layers 0, 8 "
            "and 15. Each value compares the mean of GPU-event medians."
        )
        columns = [("Control time", None)]
        labels = ("All cases", "Shared experts", "Disjoint routes")
        span, width = 0, 4.4
    heading(fig, title, desc)
    ax = fig.add_axes([0.035, 0.63 / height, 0.93, 1 - 1.83 / height])
    ax.set(xlim=(-4.6 if synthetic else -4.8, width), ylim=(rows + 0.04, -1.65))
    ax.axis("off")

    def put(x, y, s, *, color=INK, align="left", size=10):
        ax.text(x, y, s, va="center", ha=align, fontsize=size, weight="bold", color=color)

    left = -4.55 if synthetic else -4.75
    put(left, -0.45, "GPU  /  control", color=DIM)
    put(-2.62 if synthetic else -2.97, -0.45, "Expert bank" if synthetic else "Routing", color=DIM)
    if not synthetic:
        put(-1.27, -0.45, "vLLM", color=DIM, align="center")
        put(
            2.18,
            -1.2,
            "Speedup  /  vLLM time ÷ candidate time",
            color=TEAL,
            align="center",
            size=11,
        )
        for j, method in enumerate(METHODS.values()):
            put(0.59 + 1.1 * j, -0.45, method, color=DIM, align="center")
    else:
        for i, (name, _) in enumerate(columns):
            put(1.5 + i * span, -1.2, name, color=TEAL, align="center", size=11)
            for j, method in enumerate(list(METHODS.values())[:3]):
                put(0.5 + j + i * span, -0.45, method, color=DIM, align="center")
    for i, ((gpu, control), records) in enumerate(data.items()):
        y0 = 3 * i
        ax.axhline(y0, color=GRID, lw=0.8)
        put(left, y0 + 1.2, gpu, size=11)
        ax.text(left, y0 + 1.86, control, va="center", ha="left", fontsize=9.5, color=DIM)
        for j, label in enumerate(labels):
            y = y0 + j
            if synthetic:
                put(-2.62, y + 0.5, label, size=10)
                for m, (_, kind) in enumerate(columns):
                    for k, arm in enumerate("BCD"):
                        entry = records.get((f"{SHAPES[j]}_{kind}", arm))
                        cell(ax, m * span + k, y, entry, change=m == 1)
            else:
                first = next((v for (w, _), v in records.items() if w == REAL[j]), None)
                if first:
                    put(-2.97, y + 0.5, f"{label}  ({first['cases']})", size=9.5)
                    ax.text(
                        -1.27,
                        y + 0.5,
                        f"{first['baseline_us']:.1f} µs",
                        va="center",
                        ha="center",
                        fontsize=10,
                        color=DIM,
                    )
                for k, arm in enumerate(METHODS):
                    cell(ax, 0.09 + k * 1.1, y, records.get((REAL[j], arm)))
    note = "GPU event time. Triton uses the fastest unchanged control per case. "
    note += "Positive latency changes are slower. " if synthetic else "Above 1.000× is faster. "
    note += "Color saturates at 1.15× in either direction."
    finish(fig, out, "uniform" if synthetic else "real", note)


def overlap(data, out):
    data = {k: v for k, v in data.items() if any(w in OVERLAP for w, _ in v)}
    count = len(data)
    fig, axes = plt.subplots(1, count, figsize=(max(12.5, 4.05 * count), 5.65), squeeze=False)
    heading(
        fig,
        "How much does sharing experts help?",
        "Trained layer-0 router with prescribed overlap. Each point covers five ordered top-8 "
        "route pairs and uses GPU-event medians.",
    )
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.22, top=0.67, wspace=0.29)
    for i, ((gpu, control), records) in enumerate(data.items()):
        ax = axes[0, i]
        for arm, color, mark in zip(METHODS, LINES, "sDo^"):
            values = [records.get((w, arm), {}).get("speedup", float("nan")) for w in OVERLAP]
            ax.plot(
                range(9),
                values,
                color=color,
                marker=mark,
                ms=5.4,
                lw=2,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=METHODS[arm],
                zorder=3,
            )
        ax.set_title(gpu + "  ·  " + control, fontsize=11, weight="bold", color=INK, pad=12)
        ax.set_xticks(range(9))
        ax.set_xlabel("Shared experts", fontsize=10, color=DIM, labelpad=6)
        ax.set_xlim(-0.3, 8.3)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.axhline(1, color=INK, lw=1.3)
        ax.axhline(1.05, color=DIM, ls=(0, (3, 3)), lw=1.05)
        ax.tick_params(axis="both", colors=DIM, labelsize=9, length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}×"))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.027, 0.803),
        ncol=4,
        frameon=False,
        fontsize=10,
        labelcolor=INK,
    )
    finish(
        fig,
        out,
        "overlap",
        "Independent y scales. Solid line = parity. Dashed line = 1.05×. The five-group test "
        "also requires synchronized wall time.",
    )


def main(output):
    points = list(historical())
    for device in ("l40s", "h100"):
        if (ROOT / "results" / device / "kernel/summary.csv").is_file():
            points.extend(current(device))
    data = make_summary(points)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "kernel_points.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    matrix(data, output, False)
    matrix(data, output, True)
    overlap(data, output)
    print("Compared", list(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    main(parser.parse_args().out)
