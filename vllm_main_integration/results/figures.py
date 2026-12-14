"""Regenerate the Phase 1 figures from the local paired archives and profiler export."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

from .reduce import ROOT, read

COLORS = ["#164970", "#b84632", "#20827c", "#775da6", "#b07816", "#637885", "#d68361", "#555555"]


def render(raw, processed, stages_path, dest):
    dest.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 160,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.prop_cycle": plt.cycler(color=COLORS),
            "pdf.fonttype": 42,
        }
    )
    notes = []

    def panel(title, y):
        fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.set_ylabel(y)
        ax.grid(axis="y", alpha=0.2)
        return fig, ax

    def save(fig, stem, note):
        for ext in ("png", "pdf"):
            fig.savefig(dest / (stem + "." + ext), bbox_inches="tight", facecolor="white")
        plt.close(fig)
        notes.append((stem, note))

    def series(ax, frame, value, label):
        gr = frame.groupby("live_t")[value]
        med = gr.median()
        x = med.index.to_numpy()
        ax.plot(x, med, "o-", ms=4, label=label)
        ax.fill_between(x, gr.min().to_numpy(), gr.max().to_numpy(), alpha=0.11)

    def finish_t(ax):
        ax.set_xlabel("Executed tokens per layer invocation")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128], [1, 2, 4, 8, 16, 32, 64, 128])
        ax.legend(frameon=False)

    # Native and trial builders share the expert data and output layout.
    fig, ax = plt.subplots(figsize=(10.4, 5.1), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 5.1))
    ax.axis("off")
    ax.set_title(
        "How the native and candidate paths schedule the same expert work",
        loc="left",
        weight="bold",
    )
    columns = [
        (0.15, "Input"),
        (2.05, "Projection / selection"),
        (5.03, "Assignment"),
        (7.8, "Expert computation"),
    ]
    for x, t in columns:
        ax.text(x, 4.66, t, fontsize=10, weight="bold")
    for y, n, front, build in [
        (
            3.78,
            "A",
            "BF16 projection\nNative softmax + top-k",
            "Direct slots or native\nsort, owners, padded count",
        ),
        (
            2.57,
            "B",
            "BF16 projection\nNative softmax + top-k",
            "Standalone writer\nsort, owners, padded count",
        ),
        (
            1.36,
            "D",
            "Custom projection + top-k",
            "Writer runs in selection CTA\nsame native grouped format",
        ),
    ]:
        for x, width, label, color in [
            (0.15, 1.15, n + "\nBF16 X", 0),
            (2.05, 2.4, front, 0),
            (5.03, 2.17, build, 1 if n != "A" else 0),
            (7.8, 2.1, "FC1 → SwiGLU\nFC2 × weight → sum", 2),
        ]:
            ax.add_patch(
                FancyBboxPatch(
                    (x, y - 0.38),
                    width,
                    0.76,
                    boxstyle="round,pad=0.04",
                    facecolor=COLORS[color],
                    edgecolor="none",
                )
            )
            ax.text(x + width / 2, y, label, color="white", fontsize=8.3, ha="center", va="center")
        for x1, x2 in [(1.37, 1.98), (4.52, 4.96), (7.27, 7.74)]:
            ax.annotate("", (x2, y), (x1, y), arrowprops={"arrowstyle": "->", "color": "#475563"})
    ax.text(
        0.15,
        0.45,
        "Each grouped path restores original assignment-slot destinations before "
        "reducing the eight contributions.",
    )
    save(
        fig,
        "01_architecture",
        "Native model routing and the two primary alternatives. Arrow segments show "
        "logical dependencies; the upstream audit and profiler identify kernel launch "
        "boundaries.",
    )
    L = pd.read_csv(processed / "latencies.csv")
    P = pd.read_csv(processed / "paired.csv")
    shape = L.query("workload=='shape' and mode=='graph' and clock=='event'")
    sp = P.query("workload=='shape' and mode=='graph' and clock=='event'")
    fig, ax = panel("Complete routed-layer latency by executed token count", "Latency (µs)")
    for k, label in [
        ("A", "Matched stock"),
        ("G_native", "Guarded writer"),
        ("D", "Integrated grouped router"),
    ]:
        series(ax, shape[shape.arm == k], "median_us", label)
    finish_t(ax)
    save(
        fig,
        "02_latency",
        "Median of group medians and observed range. Shapes above eight use replayed prefill rows.",
    )
    fig, ax = panel("Speedup of the guarded writer across shape probes", "Stock / candidate")
    series(ax, sp[sp.contrast == "A/G_native"], "speedup", "Guarded writer")
    ax.axhline(1, color="#666", lw=0.8)
    ax.axhline(1.05, color="#888", ls="--", label="1.05× target")
    finish_t(ax)
    save(fig, "03_speedup", "Ratios are formed within randomized rounds. Band spans group medians.")
    stage = pd.read_csv(stages_path)
    st = stage[(stage.arm == "A") & (stage["mode"] == "graph")]
    b = st.groupby(["t", "stage"]).duration_us.median().unstack(fill_value=0).sort_index()
    fig, ax = panel("Native routed-layer GPU work by stage", "Profiled kernel duration (µs)")
    b.plot.bar(stacked=True, ax=ax, width=0.75, color=COLORS[: len(b.columns)])
    ax.set_xlabel("Executed tokens")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    save(
        fig,
        "04_stages",
        "CUPTI kernel durations. Laptop clocks varied during the trace. Compare stages "
        "within each bar. Unprofiled paired runs measure end-to-end latency.",
    )
    m = []
    for r in read(raw / "production_metadata.json.gz")["rows"]:
        for arm in ("native", "historical", "branch"):
            if arm + "/graph" not in r["timing"]["samples_us"]:
                continue
            m.append(
                dict(
                    live_t=r["tokens"],
                    arm=arm,
                    us=np.median(r["timing"]["samples_us"][arm + "/graph"]["event"]),
                )
            )
    m = pd.DataFrame(m)
    fig, ax = panel("Preparing native expert metadata in isolation", "GPU-event latency (µs)")
    for k in ("native", "historical", "branch"):
        d = m[m.arm == k]
        if k == "historical":
            d = d[d.live_t <= 8]
        series(ax, d, "us", k.capitalize())
    finish_t(ax)
    save(
        fig,
        "05_metadata",
        "The caller supplies selected IDs. Branch falls back outside its supported "
        "shapes; native production can bypass alignment at T1 and T2.",
    )
    fresh = P[P.workload.isin(["decode", "prefill"])]
    df = fresh[(fresh.live_t == 8) & (fresh["mode"] == "graph") & (fresh.clock == "event")]
    fig, ax = panel(
        "T8 schedule algorithm and additional router fusion", "Median microseconds saved"
    )
    xpos = np.arange(3)
    for j, (k, n) in enumerate(
        [("custom_native/C", "Standalone algorithm"), ("C/D", "Fuse the same writer")]
    ):
        vals = df[df.contrast == k].groupby("layer").saved_us.median().reindex([0, 8, 15])
        ax.bar(xpos + (j - 0.5) * 0.35, vals, 0.35, label=n)
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_xticks(xpos, ["0", "8", "15"])
    ax.set_xlabel("OLMoE layer")
    ax.legend(frameon=False)
    save(
        fig,
        "06_fusion",
        "Fresh decode and prefill have equal weight within depth. Numerical eligibility "
        "for deployable routes is reported separately.",
    )
    rows = []
    for r in read(raw / "overlap.json.gz")["rows"]:
        s = r["timing"]["samples_us"]
        direct = np.asarray(s["direct/graph"]["event"])
        for a in ("E", "B", "D", "policy"):
            rows.append(
                dict(level=r["level"], arm=a, speedup=np.median(direct / s[a + "/graph"]["event"]))
            )
    o = pd.DataFrame(rows)
    fig, ax = panel("Grouping crossover as two tokens share more experts", "Direct / candidate")
    for k, label in [
        ("E", "Grouped, native metadata"),
        ("B", "Grouped, standalone"),
        ("D", "Integrated router"),
        ("policy", "Charged GPU policy"),
    ]:
        v = o[o.arm == k].groupby("level").speedup
        ax.plot(v.median().index, v.median(), marker="o", label=label)
        ax.fill_between(v.median().index, v.min(), v.max(), alpha=0.09)
    ax.axhline(1, color="#555", lw=0.8)
    ax.set_xlabel("Shared experts out of eight")
    ax.legend(frameon=False, fontsize=8)
    save(
        fig,
        "07_overlap",
        "Synthetic inputs realize the specified overlap under the trained projection. "
        "Bands span routing-label permutations.",
    )
    f = L[
        (L.workload.isin(["decode", "prefill", "external_decode", "external_prefill"]))
        & (L["mode"] == "graph")
        & (L.clock == "event")
        & (L.arm == "A")
    ]
    fig, ax = panel("Active experts and native routed-layer latency", "Complete GPU latency (µs)")
    for t, mark in [(2, "o"), (8, "^")]:
        v = f[f.live_t == t]
        ax.scatter(v.active, v.median_us, marker=mark, label=f"T={t}", alpha=0.65)
    ax.set_xlabel("Active experts out of 64")
    ax.legend(frameon=False)
    save(
        fig,
        "08_active",
        "Each marker represents a request group and layer. An association across cases "
        "does not isolate a cause.",
    )
    fig, ax = panel(
        "Eager and graph execution at the same shapes", "Synchronized wall latency (µs)"
    )
    for mode in ("eager", "graph"):
        series(
            ax,
            L[(L.workload == "shape") & (L["mode"] == mode) & (L.clock == "wall") & (L.arm == "A")],
            "median_us",
            mode.capitalize(),
        )
    finish_t(ax)
    save(
        fig,
        "09_clocks",
        "Stock shape controls. Both measurements synchronize the same CUDA stream.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
    fig.suptitle("Frozen candidate on fresh requests at each depth", weight="bold")
    v = P[(P.contrast == "strongest/frozen") & (P["mode"] == "graph") & (P.clock == "event")]
    for ax, (prefix, title) in zip(
        axes, [("", "Templated prompts"), ("external_", "Varied prompts")]
    ):
        for k in ("decode", "prefill"):
            for t in (2, 8):
                g = v[(v.workload == prefix + k) & (v.live_t == t)].groupby("layer").speedup
                ax.plot(g.median().index, g.median(), "o-", label=f"T={t} {k}")
                ax.fill_between(g.median().index, g.min(), g.max(), alpha=0.09)
        ax.set_xticks([0, 8, 15])
        ax.set(xlabel="OLMoE layer", title=title)
        ax.axhline(1.05, color="#777", ls="--", linewidth=1)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Strongest native / frozen candidate")
    axes[1].legend(frameon=False, fontsize=8)
    save(
        fig,
        "10_depth",
        "Bands span independent confirmation groups. Winning paths require both clocks "
        "and the numerical gates.",
    )
    fig, ax = panel("Fallback overhead beyond eight tokens", "Stock − guarded path (µs)")
    d = P[
        (P.live_t > 8)
        & (P.workload == "shape")
        & (P.contrast == "A/G_native")
        & (P["mode"] == "graph")
    ]
    for clock, g in d.groupby("clock"):
        series(ax, g, "saved_us", clock.capitalize())
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xlabel("Executed tokens")
    ax.legend(frameon=False)
    save(
        fig,
        "11_fallback",
        "Negative values indicate slower fallback. Bands show the five-group spread.",
    )
    fig, ax = panel("Metadata savings and the free-schedule bound", "Median µs saved versus stock")
    v = sp[(sp.live_t >= 3) & (sp.live_t <= 8)]
    for k, n in [
        ("A/free_schedule", "Free schedule"),
        ("A/B", "Standalone writer"),
        ("A/G_native", "Guarded branch"),
    ]:
        series(ax, v[v.contrast == k], "saved_us", n)
    ax.set_xlabel("Executed tokens")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.axhline(0, color="#444", lw=0.8)
    ax.legend(frameon=False)
    save(
        fig,
        "12_budget",
        "T3–T8 use grouped expert math in both arms. A negative difference is retained.",
    )
    chunks = ["# Phase 1 figures", ""]
    for stem, note in notes:
        chunks += [f"![{note}]({stem}.png)", "", f"{note} [Vector PDF]({stem}.pdf).", ""]
    (dest / "README.md").write_text("\n".join(chunks), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "raw")
    p.add_argument("--processed", type=Path, default=ROOT / "processed")
    p.add_argument("--stages", type=Path, default=ROOT.parent / "profiling/kernel_stages.csv")
    p.add_argument("--out", type=Path, default=ROOT / "plots")
    a = p.parse_args()
    render(a.raw, a.processed, a.stages, a.out)
