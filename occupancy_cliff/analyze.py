"""Measure paired occupancy jumps, fixed-work redistribution and retained cliff size."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CLOCKS = ("event", "wall")
METRICS = ("ratio", "raw_slowdown_pct", "delta_us", "excess_us", "excess_pct")
RETENTION = (
    "delta_retained_pct",
    "raw_slowdown_retained_pct",
    "excess_us_retained_pct",
    "excess_pct_retained_pct",
)
HIST = HERE.parent / "block_study/raw/scaling.json.gz"


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        data = json.load(stream)
    if data.get("status") != "complete":
        raise ValueError(f"Incomplete raw run: {path}")
    return data


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def contrasts(low, high, work):
    """The i-th pair always comes from the same method-randomization round."""
    if not low or len(low) != len(high):
        raise ValueError("Occupancy contrasts require equal nonempty sample counts")
    ratios = [b / a for a, b in zip(low, high)]
    ratio = median(ratios)
    return {
        "ratio": ratio,
        "raw_slowdown_pct": 100 * (ratio - 1),
        "delta_us": median(b - a for a, b in zip(low, high)),
        "excess_us": median(b - work * a for a, b in zip(low, high)),
        "excess_pct": 100 * (ratio / work - 1),
    }


def historical(path):
    run = read(path)
    rows = {
        (r["mean_m"], r["seed"]): r for r in run["rows"] if r["e"] == 32 and r["kind"] == "balanced"
    }
    seeds = sorted({s for _, s in rows})
    if seeds != [0, 11, 22] or any((18, s) in rows for s in seeds):
        raise ValueError("Unexpected historical dataset")
    lines = [
        "# Historical E=32 occupancy boundaries",
        "",
        "The fixed PhaseMoE kernel used BM16/BN64/BK64 and four warps. Each of 32 active "
        "experts received the same number of assignments. The original sweep shuffled "
        "shapes independently within each seed. The rows below match shapes by seed and "
        "compare per-shape medians from seven samples. The original execution order "
        "does not pair individual rounds across occupancies. M=18 was absent.",
        "",
        "## Graph event latency in microseconds",
        "",
        "| Stage | M15 | M16 | M17 | M18 | M31 | M32 | M33 |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    details = []
    for scope in ("gate", "down", "total"):
        for mode, prefix in (("eager", ""), ("graph", "graph_")):
            for clock in CLOCKS:
                levels = {
                    (m, s): median(r["timing"]["samples_us"][prefix + scope][clock])
                    for (m, s), r in rows.items()
                }
                if (mode, clock) == ("graph", "event"):
                    vals = [
                        f"{median(levels[m, s] for s in seeds):,.1f}" if m != 18 else "Missing"
                        for m in (15, 16, 17, 18, 31, 32, 33)
                    ]
                    lines.append(f"| {scope} | " + " | ".join(vals) + " |")
                for a, b in ((15, 16), (16, 17), (31, 32), (32, 33)):
                    for s in seeds:
                        lo, hi = levels[a, s], levels[b, s]
                        details.append(
                            dict(
                                scope=scope,
                                mode=mode,
                                clock=clock,
                                seed=s,
                                low=a,
                                high=b,
                                low_us=lo,
                                high_us=hi,
                                **contrasts([lo], [hi], b / a),
                            )
                        )
    lines += [
        "",
        "## Matched graph-event changes",
        "",
        "Three values in each cell correspond to seeds 0, 11 and 22. Delta is high minus "
        "low. Excess subtracts the high latency predicted by scaling the lower latency "
        "with useful assignment count. The prediction is a reporting reference.",
        "",
        "| Stage | M | Latency ratio | Delta µs | Excess µs |",
        "|---|---|---|---|---|",
    ]
    groups = defaultdict(list)
    for r in details:
        if (r["mode"], r["clock"]) == ("graph", "event"):
            groups[(r["scope"], r["low"], r["high"])].append(r)
    for (scope, a, b), trials in groups.items():
        cols = [
            ", ".join(format(r[k], fmt) for r in trials)
            for k, fmt in (("ratio", ".3f"), ("delta_us", "+.1f"), ("excess_us", "+.1f"))
        ]
        lines.append(f"| {scope} | {a}→{b} | " + " | ".join(cols) + " |")
    lines += [
        "",
        "These tile-boundary measurements covered one PhaseMoE configuration. "
        "The new experiment measures production and fixed PhaseMoE within the same "
        "randomized rounds. [Historical raw rounds](../block_study/raw/scaling.json.gz) · "
        "[Historical workload and timing source](../block_study/scaling.py).",
    ]
    return "\n".join(lines) + "\n", details


def checked_samples(row):
    timing = row["timing"]
    samples = timing["samples_us"]
    labels = Counter(samples.keys())
    orders = timing["orders"]
    if not orders or any(Counter(order) != labels for order in orders):
        raise ValueError("Each round must visit every occupancy/method/mode exactly once")
    methods = {}
    for key, clocks in samples.items():
        shape, scope, arm, mode = key.split("/")
        if shape not in row["shapes"] or mode not in ("eager", "graph"):
            raise ValueError(f"Unexpected arm or shape {key}")
        for clock in CLOCKS:
            values = clocks[clock]
            if len(values) != len(orders) or not all(isfinite(x) and x > 0 for x in values):
                raise ValueError(f"Invalid {key} {clock} samples")
            methods[shape, scope, arm, mode, clock] = values
    return methods


def experiment(raw):
    latency, changes, seen = [], [], set()
    for row in raw["rows"]:
        base = {k: row[k] for k in ("group", "e", "seed")}
        key = tuple(base.values())
        if key in seen:
            raise ValueError(f"Duplicate trial {key}")
        seen.add(key)
        samples = checked_samples(row)
        for (shape, scope, arm, mode, clock), values in sorted(samples.items()):
            meta = row["shapes"][shape]
            detail = row["arms"][f"{shape}/{scope}/{arm}"]
            if not detail[mode + "_check"]["passed"]:
                raise ValueError(f"Failed {mode} correctness for {shape}/{scope}/{arm}")
            latency.append(
                dict(
                    **base,
                    shape=shape,
                    scope=scope,
                    arm=arm,
                    mode=mode,
                    clock=clock,
                    samples=len(values),
                    latency_us=median(values),
                    assignments=meta["assignments"],
                    tokens=meta["tokens"],
                    row_tile=detail["row_tile"],
                    useful_tiles=detail["useful_tiles"],
                    occupied_tile_slots=detail["occupied_tile_slots"],
                )
            )
        shapes = row["shapes"]
        for lo, hi in (
            ("15", "16"),
            ("16", "17"),
            ("17", "18"),
            ("16", "pairs1"),
            ("16", "pairs4"),
            ("16", "pairs8"),
            ("16", "mixed"),
            ("31", "32"),
            ("32", "33"),
        ):
            if lo not in shapes or hi not in shapes:
                continue
            work = shapes[hi]["assignments"] / shapes[lo]["assignments"]
            uniform_levels = hi.isdigit()
            edge = {}
            for key, high in samples.items():
                sh, scope, arm, mode, clock = key
                if sh != hi:
                    continue
                low_key = (lo, scope, arm, mode, clock)
                if low_key not in samples:
                    continue
                low = samples[low_key]
                facts = contrasts(low, high, work)
                prev = samples.get((str(int(lo) - 1), scope, arm, mode, clock))
                nxt = (
                    None
                    if not uniform_levels
                    else samples.get((str(int(hi) + 1), scope, arm, mode, clock))
                )
                left = (
                    [a - b for a, b in zip(low, prev)]
                    if prev is not None and uniform_levels
                    else []
                )
                right = [a - b for a, b in zip(nxt, high)] if nxt is not None else []
                neighboring = [side for side in (left, right) if side]
                excess_local = (
                    [
                        b - a - sum(s[i] for s in neighboring) / len(neighboring)
                        for i, (a, b) in enumerate(zip(low, high))
                    ]
                    if neighboring
                    else []
                )
                edge[scope, arm, mode, clock] = dict(
                    **base,
                    low=lo,
                    high=hi,
                    work_ratio=work,
                    scope=scope,
                    arm=arm,
                    mode=mode,
                    clock=clock,
                    rounds=len(low),
                    low_us=median(low),
                    high_us=median(high),
                    **facts,
                    left_slope_us=median(left) if left else None,
                    right_slope_us=median(right) if right else None,
                    delta_minus_neighbor_slope_us=median(excess_local) if excess_local else None,
                )
            for (scope, arm, mode, clock), r in edge.items():
                fixed = edge.get((scope, "fixed16", mode, clock))
                if fixed is None:
                    raise ValueError(
                        f"Missing simultaneous fixed16 comparator for {scope} {mode} {clock}"
                    )
                measures = ("delta_us", "raw_slowdown_pct", "excess_us", "excess_pct")
                for measure, field in zip(measures, RETENTION):
                    denominator = fixed[measure]
                    r["fixed_" + measure] = denominator
                    r[field] = 100 * r[measure] / denominator if denominator > 0 else None
                changes.append(r)
    return latency, changes


def aggregate(changes):
    keys = ("group", "e", "low", "high", "scope", "arm", "mode", "clock")
    groups = defaultdict(list)
    for row in changes:
        groups[tuple(row[k] for k in keys)].append(row)
    summaries = []
    metrics = (
        "low_us",
        "high_us",
        *METRICS,
        "fixed_delta_us",
        "fixed_raw_slowdown_pct",
        "fixed_excess_us",
        "fixed_excess_pct",
        "left_slope_us",
        "right_slope_us",
        "delta_minus_neighbor_slope_us",
        *RETENTION,
    )
    for key, rows in sorted(groups.items()):
        trial_seeds = sorted({r["seed"] for r in rows})
        if len(trial_seeds) != len(rows) or len(rows) < 3:
            raise ValueError(f"Need at least three distinct matched trials for {key}")
        result = dict(zip(keys, key))
        result.update(trials=len(rows), seeds=",".join(map(str, trial_seeds)))
        for k in metrics:
            vals = [r[k] for r in rows if r[k] is not None]
            for stat, op in (("median", median), ("min", min), ("max", max)):
                result[k + "_" + stat] = op(vals) if len(vals) == len(rows) else None
        summaries.append(result)
    return summaries


def render(summary):
    lines = [
        "# Paired occupancy-boundary measurements",
        "",
        "Each trial uses the same randomized round for both occupancy levels and all "
        "arms. Ratios and differences are computed within rounds, then summarized by "
        "their median per seed. Trial ranges span these per-seed estimates. Differences "
        "in microseconds are latency(high) minus latency(low).",
        "",
        "Work-normalized excess is `H − wL` in microseconds or `100 × (H/(wL) − 1)` in "
        "percent, where w is the ratio of useful assignments. The 16→17 contrast uses "
        "w=17/16. The redistributed 16→mixed control preserves assignment count and "
        "uses w=1. A linear latency model is a reference for quantifying the jump.",
        "",
        "Retention divides the production trial's change by the simultaneous fixed16 "
        "trial's change in the same scope, mode and clock. The outputs include raw delta "
        "retention, raw percentage-slowdown retention, excess-µs retention and fractional "
        "excess retention. A zero or negative "
        "fixed16 denominator leaves that trial's retention undefined. Aggregates require "
        "defined values in every trial. Negative numerators retain their sign.",
        "",
        "## E=32, 16→17 assignments per expert",
        "",
        "| Shape | Scope | Arm | Mode | Clock | H/L [range] | Delta µs | Excess µs | "
        "Raw delta retained | Raw slowdown retained | Excess µs retained | Excess % retained |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["e"] != 32 or r["low"] != "16" or r["high"] != "17":
            continue
        if r["arm"] not in ("fixed16", "phase", "vllm", "public"):
            continue
        cells = [r[k] for k in ("high", "scope", "arm", "mode", "clock")]
        cells.append(f"{r['ratio_median']:.3f} [{r['ratio_min']:.3f}, {r['ratio_max']:.3f}]")
        for k in ("delta_us", "excess_us", *RETENTION):
            value = r[k + "_median"]
            cells.append(
                "n/a" if value is None else f"{value:.1f}" + ("%" if k in RETENTION else "")
            )
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "The source-isolated staged vLLM down projection and public vLLM block answer "
        "different questions. Down-only projections have prepared metadata and inputs. "
        "The complete public block includes its native dynamic preparation and combination.",
        "",
        "The [per-trial contrasts](cliff_trials.csv) include neighboring slopes on the "
        "15→16 and 17→18 intervals and the paired difference between the boundary slope "
        "and available neighboring slopes. The [full summary](cliff_summary.csv) covers "
        "every active-expert count, mode, clock, arm and measured boundary. The "
        "[per-shape timings](latencies.csv) retain all control arms.",
    ]
    lines.extend(
        [
            "",
            "## Neighboring slopes and fixed-work control",
            "",
            "Cells give the median [minimum, maximum] over trial-level paired deltas "
            "in microseconds per batch for graph event time at E=32.",
            "",
            "| Stage and arm | 15→16 | 16→17 | 17→18 | 16→mixed | 31→32 | 32→33 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scope, arm in (
        ("down", "fixed16"),
        ("down", "vllm"),
        ("block", "fixed16"),
        ("block", "public"),
    ):
        edges = {
            (r["low"], r["high"]): r
            for r in summary
            if r["e"] == 32
            and (r["scope"], r["arm"], r["mode"], r["clock"]) == (scope, arm, "graph", "event")
        }
        cells = []
        for key in (
            ("15", "16"),
            ("16", "17"),
            ("17", "18"),
            ("16", "mixed"),
            ("31", "32"),
            ("32", "33"),
        ):
            r = edges.get(key)
            cells.append(
                "—"
                if r is None
                else f"{r['delta_us_median']:.1f} [{r['delta_us_min']:.1f}, "
                f"{r['delta_us_max']:.1f}]"
            )
        lines.append(f"| {scope} {arm} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_dose(summary):
    rows = {(r["high"], r["scope"], r["arm"], r["mode"], r["clock"]): r for r in summary}
    lines = [
        "# Occupancy crossings at fixed useful work",
        "",
        "The batch always has 64 tokens, 512 assignments and 32 active experts. Each crossing "
        "moves one assignment from an expert with 16 rows to another expert with 16 rows. "
        "The resulting 15/17 pair adds one occupied BM16 row tile. Weights, activations, "
        "assignment count and each arm's configuration stay fixed across the dose series.",
        "",
        "Each cell gives the additional microseconds per batch versus zero crossings, as "
        "the median across trials [minimum, maximum]. Within each trial, deltas use measurements "
        "from the same randomized round. The complete public block uses stock vLLM semantics. "
        "The isolated staged vLLM down projection uses matched BF16 rounding.",
    ]
    methods = (("down", "fixed16"), ("down", "vllm"), ("block", "fixed16"), ("block", "public"))
    for mode, clock, title in (
        ("graph", "event", "CUDA Graph event time"),
        ("eager", "wall", "Synchronized eager wall time"),
    ):
        lines += [
            "",
            "## " + title,
            "",
            "| Expert pairs crossing | BM16 tiles | Fixed down Δµs | vLLM down Δµs | "
            "Fixed block Δµs | Public vLLM block Δµs |",
            "|---:|---:|---:|---:|---:|---:|",
            "| 0 | 32 | 0 | 0 | 0 | 0 |",
        ]
        for shape, pairs in (("pairs1", 1), ("pairs4", 4), ("pairs8", 8), ("mixed", 16)):
            cols = []
            for scope, arm in methods:
                r = rows[shape, scope, arm, mode, clock]
                cols.append(
                    f"{r['delta_us_median']:+.1f} "
                    f"[{r['delta_us_min']:+.1f}, {r['delta_us_max']:+.1f}]"
                )
            lines.append(f"| {pairs} | {32 + pairs} | " + " | ".join(cols) + " |")
    lines += [
        "",
        "The [per-shape measurements](latencies.csv) record the actual tile size and "
        "useful tile count for each arm. The [per-trial contrasts](cliff_trials.csv) and "
        "[full summary](cliff_summary.csv) also report ratios, both timing clocks in each "
        "mode, and change relative to the simultaneous fixed16 run.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    history = sub.add_parser("historical", help="Reconstruct the archived E=32 evidence")
    history.add_argument("--raw", type=Path, default=HIST)
    history.add_argument("--report", type=Path, default=HERE / "historical.md")
    history.add_argument("--csv", type=Path)
    exp = sub.add_parser(
        "confirm",
        aliases=["dose"],
        help="Analyze a complete randomized paired confirmation or dose archive",
    )
    exp.add_argument("raw", type=Path)
    exp.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "historical":
        report, rows = historical(args.raw)
        args.report.write_text(report, encoding="utf-8")
        if args.csv:
            write_csv(args.csv, rows)
    else:
        raw = read(args.raw)
        if raw["kind"] != "occupancy cliff " + args.action:
            raise ValueError(f"Expected occupancy cliff {args.action}, got {raw['kind']}")
        latency, changes = experiment(raw)
        summary = aggregate(changes)
        args.directory.mkdir(parents=True, exist_ok=True)
        write_csv(args.directory / "latencies.csv", latency)
        write_csv(args.directory / "cliff_trials.csv", changes)
        write_csv(args.directory / "cliff_summary.csv", summary)
        report = render_dose(summary) if args.action == "dose" else render(summary)
        (args.directory / "analysis.md").write_text(report, encoding="utf-8")
        print(f"{len(latency)} per-shape trial timings, {len(changes)} matched trial contrasts")


if __name__ == "__main__":
    main()
