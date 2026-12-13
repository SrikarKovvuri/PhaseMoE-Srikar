"""Summarize paired rounds, signed effects and correctness for the metadata experiments."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from retest_vllm.effects import fixed_mix, four_cell

HERE = Path(__file__).resolve().parent
NATIVES = (
    "functional_default",
    "functional_tuned",
    "model_default",
    "model_tuned",
    "model_equal_budget",
)


def read(path):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    assert d["status"] == "complete"
    return d


def csvout(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def launch_rows(trace):
    """Extract guarded per-stream signatures; every side-stream call joins before close."""
    events = trace["events"]
    for arm in trace["schedule"]:
        tag = arm["tag"]
        bounds = [
            e for e in events if e["name"].startswith("_profile_guard_") and e["grid"][0] == tag
        ]
        if len(bounds) != 2:
            raise ValueError(f"Incomplete guarded interval {tag}")
        start = bounds[0]["ts_us"] + bounds[0]["dur_us"]
        end = bounds[1]["ts_us"]
        inside = [
            e
            for e in events
            if start - 0.05 <= e["ts_us"] < end and not e["name"].startswith("_profile_guard_")
        ]
        for idx, e in enumerate(inside):
            yield dict(
                arm=arm["method"],
                rep=arm["trial"],
                position=idx,
                stream=e["stream"],
                grid=e["grid"],
                kernel=e["name"],
                duration_us=e["dur_us"],
            )


def samples(row, mode, clock, stage=False):
    values = (row["stage"] if stage else row)["timing"]["samples_us"]
    suffix = "/" + mode
    res = {k[: -len(suffix)]: v[clock] for k, v in values.items() if k.endswith(suffix)}
    if not stage:
        for k, v in row.get("aliases", {}).items():
            res[k] = res[v]
    return res


def trial(
    rows,
    task,
    key,
    group,
    mode,
    clock,
    ratio,
    us,
    valid,
    left="",
    right="",
    baseline_us="",
    candidate_us="",
    budget_us="",
):
    rows.append(
        dict(
            workload=task,
            comparison=key,
            trial=group,
            mode=mode,
            clock=clock,
            speedup=ratio,
            saved_us=us,
            valid=bool(valid),
            baseline=left,
            candidate=right,
            baseline_us=baseline_us,
            candidate_us=candidate_us,
            budget_at_105_us=budget_us,
        )
    )


def pair(rows, task, key, group, mode, clock, sm, left, right, valid=True):
    """Choose one complete baseline per trial when comparing against several controls."""
    choices = [left] if isinstance(left, str) else left
    if not choices:
        trial(rows, task, key, group, mode, clock, "", "", False, "no eligible controls", right)
        return

    def measure(a):
        av, bv = sm[a], sm[right]
        return median(x / y for x, y in zip(av, bv, strict=True)), median(
            x - y for x, y in zip(av, bv, strict=True)
        )

    a = min(choices, key=lambda k: measure(k)[0])
    ratio, us = measure(a)
    trial(
        rows,
        task,
        key,
        group,
        mode,
        clock,
        ratio,
        us,
        valid,
        a,
        right,
        median(sm[a]),
        median(sm[right]),
        median(x / 1.05 - y for x, y in zip(sm[a], sm[right], strict=True)),
    )


def factorial(rows, task, key, group, mode, clock, sm, n0, nx, f0, fx, valid):
    result = four_cell({k: {clock: sm[k]} for k in (n0, nx, f0, fx)}, n0, nx, f0, fx, clock)
    for label, a, b in [
        ("N0/NX", n0, nx),
        ("F0/FX", f0, fx),
        ("N0/F0", n0, f0),
        ("NX/FX", nx, fx),
        ("N0/FX", n0, fx),
    ]:
        trial(
            rows,
            task,
            key + "/" + label,
            group,
            mode,
            clock,
            result[label]["ratio"],
            result[label]["saved_us"],
            valid[a] and valid[b],
            a,
            b,
            median(sm[a]),
            median(sm[b]),
            median(x / 1.05 - y for x, y in zip(sm[a], sm[b], strict=True)),
        )
    trial(
        rows,
        task,
        key + "/interaction",
        group,
        mode,
        clock,
        "",
        result["interaction_us"],
        all(valid[k] for k in (n0, nx, f0, fx)),
    )


def summarize(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in ("workload", "comparison", "mode", "clock"))].append(r)
    data = []
    for (task, key, mode, clock), rr in grouped.items():
        ratios = [r["speedup"] for r in rr if r["speedup"] != ""]
        ds = [r["saved_us"] for r in rr if r["saved_us"] != ""]
        budgets = [r["budget_at_105_us"] for r in rr if r["budget_at_105_us"] != ""]
        expected = range(2, 7) if "/L" in task else range(5, 20 if task == "route_four" else 10)
        valid = (
            len(rr) == len(expected)
            and {r["trial"] for r in rr} == set(expected)
            and all(r["valid"] for r in rr)
        )
        data.append(
            dict(
                workload=task,
                comparison=key,
                mode=mode,
                clock=clock,
                trials=len(rr),
                speedup=median(ratios) if ratios else "",
                min_ratio=min(ratios) if ratios else "",
                max_ratio=max(ratios) if ratios else "",
                saved_us=median(ds) if ds else "",
                min_us=min(ds) if ds else "",
                max_us=max(ds) if ds else "",
                budget_at_105_us=median(budgets) if budgets else "",
                min_budget_at_105_us=min(budgets) if budgets else "",
                valid=valid,
                practical=bool(ratios and valid and min(ratios) >= 1.05),
            )
        )
    return data


def mix_summary(rows):
    """Each of the 30 new request-group × layer × phase cases has multiplicity one."""
    grouped = defaultdict(list)
    for r in rows:
        if r["baseline_us"] != "" and r["workload"].startswith(("decode/L", "prefill/L")):
            grouped[r["comparison"], r["mode"], r["clock"]].append(r)
    result = []
    for (contrast, mode, clock), rr in grouped.items():
        if len(rr) != 30:
            continue
        cases = [(r["baseline_us"], r["candidate_us"], 1) for r in rr]
        result.append(
            dict(
                contrast=contrast,
                mode=mode,
                clock=clock,
                cases=len(rr),
                valid=all(r["valid"] for r in rr),
                baseline_total_us=sum(a for a, _, _ in cases),
                candidate_total_us=sum(b for _, b, _ in cases),
                ratio=fixed_mix(cases),
            )
        )
    return result


def collect(data):
    rows = []
    for r in data["rows"]:
        task = f"{r['kind']}/L{r['layer']}"
        group = r["group"]
        valid = {}
        for k, checks in r["checks"].items():
            router = "fused" if "/fused/" in k else ("packed" if k == "packed" else "native")
            valid[k] = all(c["passed"] for c in checks) and all(
                c["passed"] for c in r["route"][router]
            )
        for k, v in r["aliases"].items():
            valid[k] = valid[v]
        for mode in ("eager", "graph"):
            for clock in ("event", "wall"):
                sm = samples(r, mode, clock)
                for level in ("fixed", "tuned"):
                    for x in ("serial", "parallel"):
                        keys = [
                            f"{level}/{rt}/{mm}"
                            for rt, mm in (
                                ("native", "stock"),
                                ("native", x),
                                ("fused", "stock"),
                                ("fused", x),
                            )
                        ]
                        factorial(rows, task, level + "/" + x, group, mode, clock, sm, *keys, valid)
                    for router in ("native", "fused"):
                        a = f"{level}/{router}/serial"
                        b = f"{level}/{router}/parallel"
                        pair(
                            rows,
                            task,
                            level + "/" + router + "/two_streams",
                            group,
                            mode,
                            clock,
                            sm,
                            a,
                            b,
                            valid[a] and valid[b],
                        )
                    pair(
                        rows,
                        task,
                        level + "/standalone",
                        group,
                        mode,
                        clock,
                        sm,
                        level + "/native/stock",
                        level + "/special/stock",
                        valid[level + "/native/stock"] and valid[level + "/special/stock"],
                    )
                for label, keys in [
                    ("native", NATIVES),
                    ("router", ["fixed/fused/stock", "tuned/fused/stock", "packed"]),
                ]:
                    for k in (
                        "tuned/fused/serial",
                        "tuned/fused/parallel",
                        "tuned/special/stock",
                        "tuned/native/serial",
                        "tuned/native/parallel",
                        "tuned/fused/stock",
                    ):
                        eligible = [x for x in keys if valid[x]]
                        pair(
                            rows,
                            task,
                            label + "/" + k,
                            group,
                            mode,
                            clock,
                            sm,
                            eligible,
                            k,
                            valid[k],
                        )
                keys = [
                    "fixed/native/stock",
                    "diagnostic/native/oracle_grid",
                    "fixed/fused/stock",
                    "diagnostic/fused/oracle_grid",
                ]
                factorial(rows, task, "oracle_grid", group, mode, clock, sm, *keys, valid)
                ss = samples(r, mode, clock, True)
                for tag, a, b in [
                    ("overlap", "serial", "parallel"),
                    ("split_serial", "stock", "serial"),
                    ("split_parallel", "stock", "parallel"),
                    ("tight_grid", "stock", "oracle_grid"),
                    ("special_builder", "native_builder", "special_builder"),
                ]:
                    ok = (
                        all(r["stage"]["checks"].values())
                        and r["stage"]["assignment"]["count_equal"]
                    )
                    pair(rows, task, "stage/" + tag, group, mode, clock, ss, a, b, ok)
    for r in data.get("shape_bound", []):
        for mode in ("graph", "eager"):
            for clock in ("event", "wall"):
                pair(
                    rows,
                    "new_decode_T16/L0",
                    "safe_grid",
                    r["group"],
                    mode,
                    clock,
                    samples(r, mode, clock),
                    "native",
                    "bounded",
                    r["same"]
                    and r["fp32"]["passed"]
                    and all(
                        c["reference"]["passed"] and c["native"]["passed"] and c["replay_bitwise"]
                        for checks in r["checks"].values()
                        for c in checks
                    ),
                )
    return rows


def display(row):
    if not row["valid"]:
        return "ineligible"
    if row["speedup"] == "":
        return f"{row['saved_us']:+.1f}"
    return f"{row['speedup']:.3f}× [{row['min_ratio']:.3f}, {row['max_ratio']:.3f}], {row['saved_us']:+.1f}"  # noqa: E501


def telemetry_sources():
    return (
        "The paired and summary CSVs include eager, graph, GPU events and "
        "synchronized wall time. Each speedup and signed saving is the median of "
        "within-round pairs, followed by the median across trials. Trial ranges "
        "use independent prompt groups; repeated observations on the same group "
        "at different layers are correlated."
    )


def sample_conditions(raw):
    with raw.with_suffix(".telemetry.csv").open(encoding="utf-8", newline="") as f:
        samples = [r for r in csv.DictReader(f, skipinitialspace=True) if r["pstate"] == "P0"]
    if not samples:
        return ""

    def span(k):
        a = [float(r[k].split()[0]) for r in samples]
        return f"{min(a):g}–{max(a):g}"

    return (
        "\nIn the confirmation telemetry, "
        + str(len(samples))
        + " P0 samples spanned "
        + span("clocks.current.sm [MHz]")
        + " MHz SM clock, "
        + span("power.draw [W]")
        + " W and "
        + span("temperature.gpu")
        + " °C. [Fixed-mix total-latency ratios](fixed_mix.csv) · "
        "[Measured launch names and grids](launches.csv).\n"
    )


def report(d, summary):
    lines = [
        "# Metadata construction, launch bounds and independent FC2 work",
        "",
        (
            "Times span real top-8 BF16 OLMoE inputs to combined expert output. "
            "Positive µs favor the candidate. The tables use CUDA Graph GPU events. "
            "See the CSVs for synchronized wall results and all four clock/mode "
            "combinations."
        ),
        "",
        (
            "| Input / layer | Native prep → standalone specialized | Serial → two "
            "streams, native | Serial → two streams, fused | Exact-grid oracle, "
            "native |"
        ),
        "|---|---:|---:|---:|---:|",
    ]
    table = {(r["workload"], r["comparison"], r["mode"], r["clock"]): r for r in summary}
    workloads = sorted({r["workload"] for r in summary if r["comparison"] == "fixed/standalone"})
    for task in workloads:
        cells = [
            display(table[task, k, "graph", "event"])
            for k in (
                "fixed/standalone",
                "fixed/native/two_streams",
                "fixed/fused/two_streams",
                "oracle_grid/N0/NX",
            )
        ]
        lines.append("| " + " | ".join([task, *cells]) + " |")
    lines.extend(
        [
            "",
            (
                "| Input / layer | Full native: unsplit → parallel split | Full fused: "
                "unsplit → parallel split | Difference of these savings, µs | Fastest of "
                "five native / tuned fused parallel | Best eligible prior router / tuned "
                "fused parallel |"
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for task in workloads:
        cells = [
            display(table[task, k, "graph", "event"])
            for k in (
                "fixed/parallel/N0/NX",
                "fixed/parallel/F0/FX",
                "fixed/parallel/interaction",
                "native/tuned/fused/parallel",
                "router/tuned/fused/parallel",
            )
        ]
        lines.append("| " + " | ".join([task, *cells]) + " |")
    lines.extend(["", "## Interpretation", ""])
    fx = {
        r["contrast"]: r["ratio"]
        for r in mix_summary(collect(d))
        if (r["mode"], r["clock"]) == ("graph", "event")
    }
    lines.append(
        f"Across the fixed mix of 30 new phase/layer/groups, standalone preparation "
        f"sped up its isolated stage {fx['stage/special_builder']:.3f}× and the complete "
        f"native call {fx['fixed/standalone']:.3f}×. Concurrent FC2 improved on the "
        f"same serial split {fx['fixed/native/two_streams']:.3f}×, while splitting "
        f"versus the original FC2 yielded {fx['fixed/parallel/N0/NX']:.3f}× with native "
        f"routing and {fx['fixed/parallel/F0/FX']:.3f}× after fusion. Tuned fused "
        f"overlap achieved {fx['native/tuned/fused/parallel']:.3f}× against the strongest "
        f"eligible native and {fx['router/tuned/fused/parallel']:.3f}× against the prior "
        "router path. These ratios are computed from sums of complete-call median latencies."
    )
    lines.append("")
    for label, comp in [
        ("Specialized standalone preparation on full native calls", "fixed/standalone"),
        ("Overlap versus serial, fixed native router", "fixed/native/two_streams"),
        (
            "Splitting and overlapping versus the original FC2, fixed fused router",
            "fixed/parallel/F0/FX",
        ),
        ("Tuned fused overlap versus every eligible native control", "native/tuned/fused/parallel"),
    ]:
        wins = [
            w
            for w in workloads
            if all(
                table.get((w, comp, "graph", c), {}).get("practical", False)
                for c in ("event", "wall")
            )
        ]
        lines.append(
            f"- {label}: crossed 1.05× in every graph-event and graph-wall trial on {', '.join(wins) if wins else 'none of the tested workload/layer combinations'}."  # noqa: E501
        )
    extra = table.get(("new_decode_T16/L0", "safe_grid", "graph", "event"))
    if extra:
        wall = table["new_decode_T16/L0", "safe_grid", "graph", "wall"]
        lines.extend(
            [
                "",
                f"The shape-safe T16 change capped both projection grids at 64 row tiles versus 68 allocated. Graph event: {display(extra)} µs. Graph wall: {display(wall)} µs. T8 already uses its worst-case bound of 64. The sharper T8 oracle needs the actual number of live experts. Its bound covers both checked graph states and is supplied free. Its speedup is diagnostic.",  # noqa: E501
            ]
        )
    lines.extend(
        [
            "",
            "## What ran",
            "",
            "The guarded old-remixed trace recorded two native expert GEMMs of 2,048 "
            "CTAs each. The serial and parallel splits retained this grid on both FC2 "
            "launches. CUPTI shows two execution streams only in the parallel variant. "
            "Tightening the T16 shape-only bound changed each projection grid from "
            "2,176 to 2,048 CTAs. [Captured launch signatures](launches.csv).",
            "",
            (
                "The standalone writer consumes native IDs and writes exactly the "
                "existing padded assignment contract. Native and specialized standalone "
                "preparation both pay for allocations and launches. The four-cell stream "
                "experiment keeps FC1 and activation intact. A live partition kernel "
                "classifies singleton versus nonsingleton owner tiles and produces two "
                "owner masks. Two stock vLLM FC2 launches use separate BF16 destinations; "
                "−1 owners zero the opposite subset. A BF16 add merges disjoint results "
                "before native top-8 reduction. Serial and concurrent arms include "
                "exactly these operations. The secondary CUDA stream waits for the split "
                "and the main stream waits before combination. Both launches still run "
                "for empty partitions. Native and fused routes are validated "
                "independently. The older packed reader is a separate competitor."
            ),
            "",
            telemetry_sources(),
            "",
            (
                "One positive interaction means that X saved more microseconds after "
                "router fusion. Positive full-X savings and a positive incremental gain "
                "over the strongest router are separate questions. The strongest native "
                "comparison selects one eligible complete native control in each trial. "
                "All numerical flags remain in the CSVs. The three candidate tile "
                "configurations per complete method were trained on the first two groups "
                "before confirmation. [Raw timing, telemetry and frozen choices](raw) · "
                "[Per-trial numbers](trials.csv) · [All comparisons](summary.csv) · "
                "[Missing C/standalone/D builder control](../baseline)."
            ),
            "",
            "From the repository root in the pinned vLLM environment:",
            "",
            "```bash",
            'python -m retest_vllm.05_metadata.run train --snapshot "$SNAP" --out "$OUT/metadata"',
            (
                'python -m retest_vllm.05_metadata.run confirm --snapshot "$SNAP" --out '
                '"$OUT/metadata"'
            ),
            (
                "python -m retest_vllm.05_metadata.report --raw "
                '"$OUT/metadata/confirm.json.gz" --out "$OUT/report"'
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=HERE / "raw/confirm.json.gz")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    d = read(args.raw)
    rows = collect(d)
    sums = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    csvout(args.out / "trials.csv", rows)
    csvout(args.out / "summary.csv", sums)
    csvout(args.out / "fixed_mix.csv", mix_summary(rows))
    csvout(
        args.out / "launches.csv",
        [
            act
            for row in (*d["rows"], *d["shape_bound"])
            if "trace" in row
            for act in launch_rows(row["trace"])
        ],
    )
    (args.out / "README.md").write_text(
        report(d, sums) + sample_conditions(args.raw), encoding="utf8"
    )
