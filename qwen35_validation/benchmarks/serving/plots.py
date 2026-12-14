"""CPU-only Qwen serving figures and evidence tables, built from reduced per-stage results."""

import argparse
from pathlib import Path
from statistics import median

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from cross_hardware_validation.benchmarks.serving.common import read
from cross_hardware_validation.plots.serving import (
    GRID,
    INK,
    MUTED,
    TEAL,
    key,
    layout,
    plt,
    rows,
    save,
)
from cross_hardware_validation.serving_tables import NA, fmt, percentiles, ratio, table, workload

from .plan import CONCURRENCY, TRAFFIC

ROOT = Path(__file__).resolve().parents[2]
STAGES = dict(
    screen="Development screen",
    confirm="Held-out confirmation",
    replicate="Unseen prompts · first attempt",
    recheck="Unseen prompts · full warmup",
)
NAMES = dict(
    A="A · Auto",
    B="B · Triton",
    C="C · Native grouped",
    D="D · Builder",
    E="E · Owner",
    noise="A′ · Auto repeat",
)
PALETTE = dict(A="#384F67", B="#9BAFBD", C="#CC7B2B", D="#7766A7", E=TEAL, noise="#608AC1")
METRICS = ("tok_s", "itl_p50_ms", "itl_p95_ms")
FLAG = "† marks timing with different fixed greedy outputs. Compare only paths with matching gates."


def brief(arm):
    return "A′" if arm == "noise" else arm


def pair(r):
    return f"{brief(r['variant'])} / {brief(r['baseline'])}" + (
        "†" if r["gate_exact"] != "True" else ""
    )


class Study:
    def __init__(self, folder):
        self.folder = folder
        self.stage = folder.name
        self.name = STAGES[self.stage]
        self.audit = read(folder / "audit.json")
        self.gates = self.audit["gates"]
        self.means = rows(folder / "means.csv")
        self.ratios = rows(folder / "ratios.csv")
        self.coverage = rows(folder / "coverage.csv")
        self.deltas = rows(folder / "deltas.csv")
        self.arms = [a for a in NAMES if any(r["variant"] == a for r in self.means)]
        self.device = "GPU"
        for path in sorted((folder / "deployments").glob("*.json")):
            gpu = read(path).get("startup_status", {}).get("gpu")
            if gpu:
                self.device = gpu.replace("NVIDIA ", "")
                break

    def label(self, arm):
        return brief(arm) + ("" if self.gates[arm]["auto_exact"] else "†")


def performance(studies, out):
    methods = [NAMES[a] for a in NAMES if any(a in s.arms for s in studies)]
    colors = [PALETTE[a] for a in NAMES if any(a in s.arms for s in studies)]
    fig, axes = layout(
        "Qwen3.5 · Decode performance by client concurrency",
        "Trial means by client concurrency C. Rows use distinct workloads and scales.",
        key(zip(methods, colors)),
        len(studies),
        3,
        3.12,
        14.5,
        heading_space=0.47,
    )
    for axs, s in zip(axes, studies):
        levels = CONCURRENCY if s.stage == "screen" else (4, 6, 8)
        w = 0.84 / len(s.arms)
        for ax, k, title in zip(
            axs, METRICS, ("Output tokens / s", "Median token gap (ms)", "P95 token gap (ms)")
        ):
            ax.set_title(title, loc="left", weight="bold")
            ax.set_xticks(range(len(levels)), [f"C{i}" for i in levels])
            ax.grid(axis="y", color=GRID)
            for r in s.means:
                if r["family"] != "decode":
                    continue
                arm = r["variant"]
                x = (
                    levels.index(int(r["concurrency"]))
                    + (s.arms.index(arm) - (len(s.arms) - 1) / 2) * w
                )
                ax.bar(x, float(r[k]), w * 0.88, color=PALETTE[arm])
            ax.set_ylim(bottom=0)
        labels = ", ".join(s.label(a) for a in s.arms)
        axs[0].text(
            0,
            1.24,
            f"{s.name}   /   {s.device}   /   {labels}",
            transform=axs[0].transAxes,
            weight="bold",
            color=TEAL,
            fontsize=13,
        )
    save(fig, out / "serving.png", FLAG)


def distributions(s, out):
    samples = {
        (r["family"], r["variant"], int(r["concurrency"])): 100 * (float(r["tok_s"]) - 1)
        for r in s.ratios
        if r["baseline"] == "A"
    }
    arms = [a for a in s.arms if a != "A"]
    if not samples or not arms:
        return
    fig, axes = layout(
        f"Qwen3.5 · Throughput across development traffic   /   {s.device}",
        "One paired trial per cell, relative to automatic vLLM. Color saturates at ±10%.",
        key([("Slower", "#B95435"), ("Faster", TEAL)]),
        2,
        2,
        3.1,
        13,
    )
    fig.subplots_adjust(left=0.095, wspace=0.25, hspace=0.43)
    cmap = LinearSegmentedColormap.from_list("change", ["#B95435", "#FAFAF8", TEAL])
    for ax, f in zip(axes.flat, TRAFFIC):
        ax.set_title(f.title(), loc="left", weight="bold")
        ax.set_xticks(range(len(CONCURRENCY)), [f"C{c}" for c in CONCURRENCY])
        ax.set_yticks(range(len(arms)), [s.label(a) for a in arms])
        data = []
        for y, a in enumerate(arms):
            data.append([])
            for x, c in enumerate(CONCURRENCY):
                value = samples.get((f, a, c))
                data[-1].append(value if value is not None else float("nan"))
                text = NA if value is None else f"{value:+.1f}%"
                ax.text(
                    x,
                    y,
                    text,
                    ha="center",
                    va="center",
                    color="white" if value and abs(value) > 6.5 else INK,
                )
        ax.imshow(data, cmap=cmap, vmin=-10, vmax=10, aspect="auto")
    save(fig, out / "serving_workloads.png", FLAG)


def activation(studies, primary, out):
    panels = []
    for s in studies:
        for mode in ("scheduler", "operator"):
            cells = {
                r["workload"]: r
                for r in s.coverage
                if r["variant"] == primary
                and r["mode"] == mode
                and r["workload"].startswith("decode_c")
            }
            if cells:
                panels.append((s, mode, cells))
    if not panels:
        return
    colors = ["#8AB8D1", "#465D78", "#D89737", TEAL]
    labels = ["Live T8", "Executed T8", "Eligible size", "Patch active"]
    if not any(mode == "operator" for _, mode, _ in panels):
        labels = labels[:-1]
        colors = colors[:-1]
    fig, axes = layout(
        f"Qwen3.5 · Decode calls on path {primary}",
        "Each call is one MoE layer. Only operator probes measure actual activation.",
        key(zip(labels, colors)),
        len(panels),
        1,
        2.15,
        12.5,
    )
    fig.subplots_adjust(hspace=0.81)
    for ax, (s, mode, cells) in zip(axes.flat, panels):
        ax.set_title(
            f"{s.name}   /   {s.device}   /   {mode.title()} probe",
            loc="left",
            fontsize=12,
            weight="bold",
        )
        levels = CONCURRENCY if s.stage == "screen" else (4, 6, 8)
        ax.set_xticks(range(len(levels)), [f"C{c}" for c in levels])
        ax.set_ylim(0, 117)
        ax.set_yticks([0, 50, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", color=GRID)
        for i, c in enumerate(levels):
            r = cells.get(f"decode_c{c}")
            if not r:
                continue
            fields = ("live_t8", "executed_t8", "eligible", "activated")
            if mode == "scheduler":
                fields = fields[:-1]
            w = 0.71 / len(fields)
            for j, k in enumerate(fields):
                y = 100 * int(r[k]) / int(r["calls"])
                x = i + (j - (len(fields) - 1) / 2) * w
                ax.bar(x, y, width=0.91 * w, color=colors[j])
                if k == "activated":
                    ax.text(
                        x, y + 3, f"{y:.1f}%", ha="center", color=TEAL, weight="bold", fontsize=10
                    )
    save(
        fig,
        out / "serving_coverage.png",
        "Separate diagnostic replays generate 24 tokens per decode request.",
    )


def matched_decode(studies, out):
    """Show every C8 paired observation and whether the live responses agreed."""
    data = []
    for s in studies:
        if s.stage not in ("confirm", "recheck"):
            continue
        for ref, arm in ("BD", "BE", "DE"):
            samples = [
                r
                for r in s.deltas
                if r["family"] == "decode"
                and int(r["concurrency"]) == 8
                and (r["baseline"], r["variant"]) == (ref, arm)
                and r["gate_exact"] == "True"
            ]
            if len(samples) == 5:
                group = "Held out" if s.stage == "confirm" else "Repeat"
                names = dict(B="Triton", D="Builder", E="Owner")
                data.append((f"{group} · {names[arm]} vs {names[ref]}", samples))
    if not data:
        return
    marks = [
        Line2D([], [], ls="", marker="o", color=TEAL, label="All 32 responses matched"),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            color="#bb6a30",
            markerfacecolor="white",
            label="Some responses differed",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="|",
            markersize=14,
            markeredgewidth=2.5,
            color=INK,
            label="Paired median",
        ),
    ]
    fig, axes = layout(
        "Qwen3.5 · Grouping in full-model Triton serving",
        "Concurrency eight, five trials per row. All paths passed the same fixed generation check.",
        marks,
        1,
        3,
        1.15 + 0.74 * len(data),
        12.5,
    )
    fig.subplots_adjust(left=0.245, wspace=0.18)
    for j, (ax, metric, title) in enumerate(
        zip(axes[0], METRICS, ("Throughput", "Median token gap", "P95 token gap"), strict=True)
    ):
        ax.set_title(title, weight="bold")
        ax.axvline(0, color=MUTED, linestyle="--", lw=1)
        ax.set_ylim(len(data) - 0.5, -0.5)
        ax.set_yticks(range(len(data)), [label if j == 0 else "" for label, _ in data])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="x", color=GRID)
        ax.margins(x=0.12)
        for y, (_, samples) in enumerate(data):
            values = [100 * (float(r[metric]) - 1) for r in samples]
            ax.hlines(y, min(values), max(values), color=GRID, lw=2)
            ax.plot(median(values), y, marker="|", ms=30, mew=2.5, color=INK)
            for i, (x, r) in enumerate(zip(values, samples, strict=True)):
                changed = int(r["changed"]) > 0
                ax.scatter(
                    x,
                    y + 0.12 * (i - 2),
                    s=32,
                    zorder=3,
                    edgecolor="#bb6a30" if changed else TEAL,
                    linewidth=1.5,
                    facecolor="white" if changed else TEAL,
                )
    save(
        fig,
        out / "matched_decode.png",
        "Positive is faster. Each dot represents one trial. Open dots flag differences "
        "in streamed output hashes under continuous batching.",
    )


def paired(studies, out):
    panels = []
    for s in studies:
        data = [r for r in s.ratios if r["family"] == "decode" and s.stage != "screen"]
        if data:
            panels.append((s, sorted(data, key=lambda r: (int(r["concurrency"]), pair(r)))))
    if not panels:
        return
    keys = [
        Line2D([], [], marker="o", color=TEAL, label="Median and observed range"),
        Line2D([], [], marker=".", color=MUTED, ls="", label="Individual trial"),
    ]
    height = max(3.1, max(len(data) for s, data in panels) * 0.4 + 1)
    fig, axes = layout(
        "Qwen3.5 · Matched decode trials",
        "Throughput uses test / reference. Token gaps use reference / test. "
        "Positive values favor the test.",
        keys,
        len(panels),
        3,
        height,
        14,
        heading_space=0.39,
    )
    fig.subplots_adjust(left=0.14, hspace=0.52)
    for axs, (s, data) in zip(axes, panels):
        box = axs[0].get_position()
        fig.text(
            box.x0,
            box.y1 + 0.58 / fig.get_figheight(),
            f"{s.name}   /   {s.device}",
            color=TEAL,
            weight="bold",
            fontsize=13,
        )
        for j, (ax, k, title) in enumerate(
            zip(axs, METRICS, ("Output throughput", "Median token gap", "P95 token gap"))
        ):
            ax.set_title(title, loc="left", weight="bold")
            ax.axvline(0, color=INK, lw=1)
            ax.grid(axis="x", color=GRID)
            ax.xaxis.set_major_formatter(PercentFormatter(100))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            names = []
            for y, r in enumerate(data):
                names.append(f"C{r['concurrency']}   {pair(r)}")
                if not r.get(k):
                    continue
                mid, lo, hi = [100 * (float(r[k + x]) - 1) for x in ("", "_min", "_max")]
                ax.hlines(y, lo, hi, color=TEAL, lw=1.7)
                ax.scatter(mid, y, color=TEAL, s=45, zorder=3)
                values = [
                    100 * (float(d[k]) - 1)
                    for d in s.deltas
                    if d[k] and pair(d) == pair(r) and workload(d) == workload(r)
                ]
                ax.scatter(values, [y + 0.19] * len(values), color=MUTED, s=12)
            ax.set_yticks(range(len(names)), names if not j else [""] * len(names))
            ax.set_ylim(len(names) - 0.45, -0.5)
            ax.margins(x=0.09)
    save(fig, out / "serving_paired.png", FLAG)


INTRO = """# Qwen3.5 full-model measurements

A is production auto, A′ a second stock engine and B unchanged Triton. C uses native grouping,
D the standalone builder and E implicit ownership. C followed by a number denotes client
concurrency. The [protocol](../../benchmarks/serving/README.md) defines the frozen workloads,
time boundaries, deployment order and numerical checks.

**† indicates a numerical diagnostic.** Never credit a production gain for a mismatched
A comparison. A matched B result isolates the change within Triton. Passing 1,024
greedy token checks does not prove equivalence beyond those prompts. A dash means
unavailable evidence.

- Paired throughput ratios use test divided by reference. Latency ratios use reference
  divided by test. Values above 1 favor the test. Entries are median [range] and slower
  P95 medians are bold. Descriptive 95% percentile intervals resample whole paired
  trials. Trials share deployments and prompts. Individual tokens are never replicates.
- Absolute values average per-trial statistics. Latency columns show P50 / P95 in ms.
  ITL is the inter-token gap, TPOT time per output token, TTFT time to first token
  and E2E time through completion. Memory is sampled after trials.
- Scheduler probes count live and executed shapes. Only operator probes measure
  activation, fallback and expert overlap. T8 reduction is the fraction of 64
  assignments reusing an expert in a live eight-row decode call.
"""


def checks(s):
    gate_rows = []
    for a in NAMES:
        g = s.gates.get(a)
        if not g:
            continue
        auto = g["auto"]
        diffs = auto["first_differences"]
        triton = g.get("triton")
        gate_rows.append(
            [
                brief(a),
                "Yes" if g["admitted"] else "No",
                "Pass" if g["auto_exact"] else "Fail",
                ("Pass" if triton["exact_tokens"] else "Fail") if triton else NA,
                len(diffs),
                min((d["step"] + 1 for d in diffs), default=NA),
                fmt(auto["max_abs_logprob"], ".5g"),
            ]
        )
    teacher = []
    for file in sorted((s.folder / "teacher").glob("*.stock.json.gz")):
        r = read(file)["comparison"]
        source = read(file.with_name(file.name.replace(".stock.", ".")))
        teacher.append(
            [
                source["arm"],
                source["step"] + 1,
                source["step"] - source["prev"],
                r["tokens"],
                "Pass" if r["exact_tokens"] else "Fail",
                fmt(r["max_abs_logprob"], ".5g"),
            ]
        )
    return [
        table(
            "Fixed greedy checks",
            "Path | Admitted | vs A | vs B | Changed vs A | First drift | Max logprob gap vs A",
            gate_rows,
        ),
        table(
            "Teacher-forced replay against fresh stock",
            "Path | First drift | Forced prefix | Tokens scored | IDs match | Max logprob gap",
            teacher,
        ),
    ]


def interval(r, k):
    return f"{float(r[k + '_lo']):.4f}–{float(r[k + '_hi']):.4f}" if r[k + "_lo"] else NA


def tables(s):
    stage = s.stage
    audit = s.audit
    errors = len(audit["bad_deployments"])
    failed = ", ".join(audit["missing_gates"])
    sections = [
        f"## {s.name} · {s.device}",
        f"{audit['verified']} of {audit['trials']} saved trials passed deployment checks. "
        f"{audit['failures']} requests failed. {errors} deployment attempts were incomplete. "
        f"{len(audit['missing_trials'])} trials are missing among admitted arms. "
        f"[Trials](../serving/{stage}/deltas.csv) · [Audit](../serving/{stage}/audit.json)",
    ]
    if failed:
        sections.append(f"Missing numerical gates for {failed}.")
    sections.extend(checks(s))
    metrics = (*METRICS, "ttft_p95_ms", "e2e_p95_ms")
    changes = [
        [workload(r), pair(r), r["trials"], *(ratio(r, k) for k in metrics)] for r in s.ratios
    ]
    intervals = [
        [workload(r), pair(r), *(interval(r, k) for k in METRICS)]
        for r in s.ratios
        if int(r["trials"]) >= 3
    ]
    absolute = []
    for r in s.means:
        prefix = [workload(r), s.label(r["variant"]), r["trials"], fmt(r["tok_s"]), fmt(r["req_s"])]
        vals = [percentiles(r, k) for k in ("itl", "tpot", "ttft", "e2e")]
        absolute.append([*prefix, *vals, r["memory_mib"] or NA, r["failures"]])
    sections.extend(
        [
            table(
                "Paired ratios",
                "Workload | Test / ref | Trials | Tok/s | ITL P50 | ITL P95 | TTFT P95 | E2E P95",
                changes,
            ),
            table(
                "Whole-trial bootstrap intervals",
                "Workload | Test / ref | Tok/s | ITL P50 | ITL P95",
                intervals,
            ),
            table(
                "Absolute measurements",
                "Workload | Path | Trials | Tok/s | Req/s | ITL | TPOT | TTFT | E2E | MiB | Errors",
                absolute,
            ),
        ]
    )
    if stage != "screen":
        detail = []
        for r in s.deltas:
            detail.append(
                [
                    workload(r),
                    pair(r),
                    1 + int(r["repetition"]),
                    *(fmt(r[k], ".4f") for k in metrics),
                    f"{r['changed']}/{r['requests']}",
                ]
            )
        sections.append(
            table(
                "Individual trial ratios and changed completion hashes",
                "Workload | Test / ref | Trial | Tok/s | ITL P50 | ITL P95 | "
                "TTFT P95 | E2E P95 | Changed",
                detail,
            )
        )
    shapes = []
    for r in s.coverage:
        cols = [r[k] for k in ("calls", "live_t8", "executed_t8", "padded", "eligible")]
        shapes.append(
            [
                r["workload"],
                brief(r["variant"]),
                r["mode"],
                *cols,
                fmt(r["activation_rate"], ".2%"),
                r["fallback"] or NA,
                fmt(r["t8_mean_unique"]),
                fmt(r["t8_reduction"], ".2%"),
            ]
        )
    sections.append(
        table(
            "Actual execution in diagnostic replays",
            "Cell | Path | Probe | Calls | Live T8 | Executed T8 | Padded | Eligible | "
            "Active | Fallback | T8 unique | T8 reduction",
            shapes,
        )
    )
    return "\n\n".join(x.rstrip() for x in sections if x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results" / "serving")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "comparison")
    p.add_argument("--plots", type=Path, default=ROOT / "plots")
    args = p.parse_args()
    studies = [Study(args.root / k) for k in STAGES if (args.root / k / "audit.json").exists()]
    if not studies:
        p.error("No reduced stages under --root")
    args.out.mkdir(parents=True, exist_ok=True)
    args.plots.mkdir(parents=True, exist_ok=True)
    result = "\n\n".join([INTRO.rstrip(), *(tables(s) for s in studies)]) + "\n"
    (args.out / "serving.md").write_text(result, encoding="utf8")
    chosen = args.root / "screen" / "choice.json"
    primary = read(chosen)["primary"] if chosen.exists() else None
    complete = [s for s in studies if s.arms]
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
            **{f"axes.spines.{side}": False for side in ("left", "bottom", "top", "right")},
        }
    ):
        if complete:
            performance(complete, args.plots)
        for s in studies:
            if s.stage == "screen":
                distributions(s, args.plots)
        if primary:
            activation(studies, primary, args.plots)
        paired(studies, args.plots)
        matched_decode(studies, args.plots)


if __name__ == "__main__":
    main()
