"""Recover all paired contrasts, four-cell interactions and fixed-mix production comparisons."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from retest_vllm.effects import four_cell

NATIVE = (
    "functional_default",
    "functional_tuned",
    "model_default",
    "model_tuned",
    "model_equal_budget",
)


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def csvfile(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def comparisons(timing, ref, cand, mode, clock):
    a = timing[ref + "/" + mode][clock]
    b = timing[cand + "/" + mode][clock]
    assert len(a) == len(b) and a
    return dict(
        ratio=median([x / y for x, y in zip(a, b)]),
        saved_us=median([x - y for x, y in zip(a, b)]),
        base_us=median(a),
        candidate_us=median(b),
    )


def correct(check):
    return all(c["passed"] for c in check) if isinstance(check, list) else check["passed"]


def analyze(raw, dest, kind):
    a = read(raw / "diagnostic.json.gz")
    b = read(raw / "routed.json.gz")
    assert a["status"] == b["status"] == "complete"
    out = []
    real = []
    interactions = []
    aggregates = []
    names = (
        ("stock", "fixed", "dispatch", "short")
        if kind == "tail"
        else ("stock", "static", "row", "column", "static_col")
    )
    pairs = [(names[0], z) for z in names[1:]] + (
        [("fixed", "dispatch"), ("dispatch", "short"), ("fixed", "short")]
        if kind == "tail"
        else [
            ("static", "row"),
            ("row", "column"),
            ("static", "static_col"),
            ("static_col", "column"),
        ]
    )
    for row in a["rows"]:
        for base, cand in pairs:
            for scope in ("fc1", "fc2", "block"):
                aa = base + "/" + scope
                bb = cand + "/" + scope
                if aa not in row["checks"] or bb not in row["checks"]:
                    continue
                for mode in ("graph", "eager"):
                    for clock in ("event", "wall"):
                        out.append(
                            dict(
                                family=row["family"],
                                case=row["case"],
                                level=row["level"],
                                seed=row["seed"],
                                tiles=row["tiles"],
                                tail=row["one_live_tiles"],
                                rounds=row["rounds"],
                                scope=scope,
                                mode=mode,
                                clock=clock,
                                base=base,
                                candidate=cand,
                                valid=correct(row["checks"][aa]) and correct(row["checks"][bb]),
                                **comparisons(row["timing"]["samples_us"], aa, bb, mode, clock),
                            )
                        )
    known = {}
    for row in b["rows"]:
        for k, checks in row["checks"].items():
            known[k] = known.get(k, True) and correct(checks)
    for row in b["rows"]:
        t = row["timing"]["samples_us"]
        identity = dict(kind=row["kind"], layer=row["layer"], step=row["step"], group=row["group"])
        for mode in ("graph", "eager"):
            for clock in ("event", "wall"):
                cells = [
                    (p + "/" + u, p + "/" + v)
                    for p in ("matched", "tuned")
                    for u, v in (
                        ("N0", "NX"),
                        ("F0", "FX"),
                        ("N0", "F0"),
                        ("NX", "FX"),
                        ("N0", "FX"),
                    )
                ]
                probes = (
                    (
                        ("0", "fixed"),
                        ("fixed", "dispatch"),
                        ("dispatch", "X"),
                        ("0", "fc1_only"),
                        ("0", "fc2_only"),
                        ("fc1_only", "X"),
                        ("fc2_only", "X"),
                    )
                    if kind == "tail"
                    else (
                        ("0", "static"),
                        ("static", "row"),
                        ("row", "column"),
                        ("static", "column"),
                    )
                )
                cells.extend(
                    ("matched/" + r + s, "matched/" + r + e) for r in ("N", "F") for s, e in probes
                )
                for candidate in ("tuned/NX", "tuned/FX", "packed"):
                    fastest = min(
                        NATIVE, key=lambda n: comparisons(t, n, candidate, mode, clock)["ratio"]
                    )
                    cells.append(("strongest:" + fastest, candidate))
                eligible = [k for k in ("tuned/F0", "packed") if known[k]]
                if eligible:
                    fastest = min(
                        eligible, key=lambda z: comparisons(t, z, "tuned/FX", mode, clock)["ratio"]
                    )
                    cells.append(("best_router:" + fastest, "tuned/FX"))
                for baseline, candidate in cells:
                    base = baseline.split(":", 1)[-1]
                    key = baseline.split(":", 1)[0] if ":" in baseline else baseline
                    real.append(
                        dict(
                            **identity,
                            mode=mode,
                            clock=clock,
                            base=key,
                            candidate=candidate,
                            measured_base=base,
                            eligible=known[base] and known[candidate],
                            local_valid=correct(row["checks"][base])
                            and correct(row["checks"][candidate]),
                            **comparisons(t, base, candidate, mode, clock),
                        )
                    )

                keys = ["matched/" + k + "/" + mode for k in ("N0", "NX", "F0", "FX")]
                measured = four_cell(t, *keys, clock=clock)
                interactions.append(
                    dict(
                        **identity,
                        mode=mode,
                        clock=clock,
                        extra_X_saving_after_fusion_us=measured["interaction_us"],
                    )
                )

    def groups(rows, columns):
        g = defaultdict(list)
        for r in rows:
            g[tuple(r[k] for k in columns)].append(r)
        return g

    body64 = b.get("prefill64", [])
    ok64 = {
        name: all(correct(row["checks"][name]) for row in body64)
        for name in (
            "functional_default",
            "functional_tuned",
            "factory_default",
            "factory_tuned",
            "N0",
            "NX",
            "tuned_NX",
        )
    }
    for row in body64:
        timing = row["timing"]["samples_us"]
        for mode in ("graph", "eager"):
            for clock in ("event", "wall"):
                native = (
                    "functional_default",
                    "functional_tuned",
                    "factory_default",
                    "factory_tuned",
                )
                best = min(
                    native, key=lambda k: comparisons(timing, k, "tuned_NX", mode, clock)["ratio"]
                )
                for label, base, cand in (
                    ("matched/N0", "N0", "NX"),
                    ("strongest", best, "tuned_NX"),
                ):
                    real.append(
                        dict(
                            kind=row["kind"],
                            layer=row["layer"],
                            step=0,
                            group=row["group"],
                            mode=mode,
                            clock=clock,
                            base=label,
                            candidate=cand,
                            measured_base=base,
                            eligible=ok64[base] and ok64[cand],
                            local_valid=correct(row["checks"][base])
                            and correct(row["checks"][cand]),
                            **comparisons(timing, base, cand, mode, clock),
                        )
                    )
    cols = ("kind", "layer", "mode", "clock", "base", "candidate")
    sr = []
    for key, rs in groups(real, cols).items():
        ratios = [r["ratio"] for r in rs]
        sr.append(
            dict(
                zip(cols, key),
                ratio=median(ratios),
                low=min(ratios),
                high=max(ratios),
                saved_us=median(r["saved_us"] for r in rs),
                valid=all(r["eligible"] for r in rs),
                passes=all(r["eligible"] and r["ratio"] >= 1.05 for r in rs),
            )
        )
    cols = ("mode", "clock", "base", "candidate")
    for key, rs in groups([r for r in real if r["kind"] in ("decode", "prefill")], cols).items():
        base = sum(r["base_us"] for r in rs)
        cand = sum(r["candidate_us"] for r in rs)
        aggregates.append(
            dict(
                zip(cols, key),
                cells=len(rs),
                base_total_us=base,
                candidate_total_us=cand,
                ratio=base / cand,
                eligible=all(r["eligible"] for r in rs),
            )
        )
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("diagnostic", out),
        ("routed_trials", real),
        ("routed_summary", sr),
        ("interactions", interactions),
        ("fixed_mix", aggregates),
    ):
        csvfile(dest / (name + ".csv"), rows)
    endpoints = []
    for row in a.get("endpoint_pairs", []):
        for name in ("stock", "fixed", "dispatch", "short"):
            for stage in ("fc1", "fc2", "block"):
                tag = name + "/" + stage
                for mode in ("graph", "eager"):
                    for clock in ("event", "wall"):
                        # Reverse ratio is T17/T16, positive delta extra time at T17.
                        vals = comparisons(
                            row["timing"]["samples_us"], "17/" + tag, "16/" + tag, mode, clock
                        )
                        endpoints.append(
                            dict(
                                seed=row["seed"],
                                method=name,
                                scope=stage,
                                mode=mode,
                                clock=clock,
                                slowdown=vals["ratio"],
                                extra_us=vals["saved_us"],
                                valid=all(correct(row["checks"][str(n)][tag]) for n in (16, 17)),
                            )
                        )
    csvfile(dest / "endpoint_pairs.csv", endpoints)
    workloads = []
    from collections import Counter

    for row in [*b["rows"], *body64]:
        state = row["checks"]["N0" if row["kind"] == "prefill64" else "matched/N0"][0]
        counts = Counter(e for token in state["expert_ids"] for e in token)
        hist = Counter(counts.values())
        workloads.append(
            dict(
                kind=row["kind"],
                group=row["group"],
                layer=row["layer"],
                step=row["step"],
                active=len(counts),
                tiles_m16=sum((n + 15) // 16 for n in counts.values()),
                one_live_m16=sum(n % 16 == 1 for n in counts.values()),
                histogram=json.dumps(dict(sorted(hist.items()))),
                ids_sha256=state["route_sha256"],
            )
        )
    csvfile(dest / "real_occupancy.csv", workloads)
    checks = []
    for row in [*b["rows"], *body64]:
        for name, states in row["checks"].items():
            for changed, ck in enumerate(states):
                checks.append(
                    dict(
                        kind=row["kind"],
                        layer=row["layer"],
                        group=row["group"],
                        step=row["step"],
                        arm=name,
                        state=changed,
                        passed=ck["passed"],
                        ids_exact=ck.get("slots_exact", "native factory output only"),
                        prob_pass=ck.get("prob_close", ""),
                        prob_error=ck.get("prob_max_abs", ""),
                        native_eager=ck["native_eager"]["passed"],
                        native_graph=ck["native_graph"]["passed"],
                        fp32_eager=ck["ref_eager"]["passed"],
                        fp32_graph=ck["ref_graph"]["passed"],
                        output_bitwise=ck["output_bitwise"],
                        replay_bitwise=ck["replay_bitwise"],
                    )
                )
    csvfile(dest / "numerics.csv", checks)
    return a, b, out, sr, aggregates


def detailed_report(path, a, b, diagnostics, summary, aggregate, kind, raw):
    names = ("fixed", "short") if kind == "tail" else ("static", "row")
    selected = [
        r
        for r in diagnostics
        if r["family"] == "cliff"
        and r["level"] == 16
        and r["rounds"] >= 50
        and r["base"] == names[0]
        and r["candidate"] == names[1]
        and r["mode"] == "graph"
        and r["clock"] == "event"
    ]

    def stats(values):
        return f"{median(values):.3f} [{min(values):.3f}, {max(values):.3f}]"

    def value(r):
        return f"{r['ratio']:.3f} [{r['low']:.3f}, {r['high']:.3f}]"

    def marker(r):
        return "pass" if r["passes"] else "ineligible" if not r["valid"] else "miss"

    lines = [
        "# Paired accelerator results",
        "",
        "Each speedup divides the baseline latency by the candidate latency in the same round. "
        "Tables show the median of five trial medians and their range. The 1.05× criterion "
        "requires every eligible trial to reach that threshold for the given mode and clock.",
        "",
        "## Controlled expert execution",
        "",
        f"With 16 boundary crossings, the controlled comparison is {names[0]} / {names[1]}. "
        "The 64 tokens supply 512 assignments over 32 experts and 48 M16 tiles. "
        "These five trials use routing-label permutations of a synthetic layout.",
        "",
        "| Region | Graph event ratio [range] | Median µs saved |",
        "| --- | ---: | ---: |",
    ]
    for scope in ("fc1", "fc2", "block"):
        rs = [r for r in selected if r["scope"] == scope]
        if rs:
            lines.append(
                f"| {scope} | {stats([r['ratio'] for r in rs])} "
                f"| {median(r['saved_us'] for r in rs):+.1f} |"
            )
    if kind == "tail":
        ep = list(csv.DictReader((path / "endpoint_pairs.csv").open(encoding="utf8")))
        lines += [
            "",
            "### Uniform M16 to M17",
            "",
            "Each randomized round includes adjacent occupancies at 32 active experts. "
            "The M17 batch appends four tokens to M16. Native row height stays at 16. "
            "The ratio gives time at M17 divided by time at M16.",
            "",
            "| Routine | FC1 slowdown | FC2 slowdown | Expert-block slowdown |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name in ("stock", "fixed", "dispatch", "short"):
            vals = [
                stats(
                    [
                        float(r["slowdown"])
                        for r in ep
                        if r["method"] == name
                        and r["scope"] == scope
                        and r["mode"] == "graph"
                        and r["clock"] == "event"
                    ]
                )
                for scope in ("fc1", "fc2", "block")
            ]
            lines.append("| " + name + " | " + " | ".join(vals) + " |")
    else:
        fr = (
            json.loads((raw / "frozen.json").read_text())
            if (raw / "frozen.json").exists()
            else None
        )
        if fr:
            lines += [
                "",
                f"Development selected {fr['worker']} workers, then {fr['order']} tile order.",
            ]
    lines += [
        "",
        "## Compiled kernel resources",
        "",
        "Resources are for the profiled 48-row-tile M16 cliff input. Resident warps are the "
        "CUDA driver's limit per SM for this binary and launched block size.",
        "",
        "| Kernel | Registers / thread | Shared bytes / CTA | Static SASS instructions "
        "| Max resident warps / SM |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for tag, bininfo in sorted(a["resources"].items()):
        ins = sum(bininfo["sass_static_opcodes"].values()) or "unavailable"
        warps = bininfo["driver_occupancy"].get("max_warps_per_sm", "unavailable")
        lines.append(
            f"| {tag} | {bininfo['n_regs']} | {bininfo['shared_bytes']} | {ins} | {warps} |"
        )
    fallback_sizes = sorted(
        {
            tuple(r["configured_graph_sizes"])
            for r in b.get("prefill64", [])
            if not r.get("size_in_serving_graphs", True)
        }
    )
    if fallback_sizes:
        lines += [
            "",
            f"The serving policy's configured CUDA Graph sizes were "
            f"{list(fallback_sizes[0])}. T64 graphs below are exact-shape isolated replays; "
            "the eager measurements retain the shipped dispatch.",
        ]
    lines += [
        "",
        "## Full routed block",
        "",
        "Each T8 input begins at the trained router. X is the short routine or frozen worker "
        "pool for this experiment. The four matched cells use identical tiles and output "
        "layout. Stock and unchanged model-factory production comparisons use independently "
        "frozen complete configurations. A T=64 row has no F0 or FX because the previous "
        "fused router supports at most eight tokens. Its strongest native control is selected "
        "among shipped and tuned public and model-factory arms.",
        "",
        "| Input and layer | N0/NX graph event | F0/FX graph event | Strongest native / candidate "
        "event [range] | µs saved | Event target | Graph wall [range] | Wall target |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for workload, layer in sorted(set((r["kind"], r["layer"]) for r in summary)):
        subset = [
            r
            for r in summary
            if r["kind"] == workload and r["layer"] == layer and r["mode"] == "graph"
        ]

        def cell(base, cand, clock="event"):
            return next(
                r for r in subset if (r["base"], r["candidate"], r["clock"]) == (base, cand, clock)
            )

        if workload == "prefill64":
            n, f = cell("matched/N0", "NX"), None
            cand = "tuned_NX"
        else:
            n, f = cell("matched/N0", "matched/NX"), cell("matched/F0", "matched/FX")
            cand = "tuned/FX"
        ev = cell("strongest", cand)
        wall = cell("strongest", cand, "wall")
        lines.append(
            f"| {workload} L{layer} | {value(n)} | {value(f) if f else '—'} | "
            f"{value(ev)} | {ev['saved_us']:+.1f} | {marker(ev)} | {value(wall)} | {marker(wall)} |"
        )
    interactions = list(csv.DictReader((path / "interactions.csv").open(encoding="utf8")))
    lines += [
        "",
        "## Router interaction at T8",
        "",
        "These graph-event comparisons use the matched tiles. Each interaction gives "
        "the extra microseconds saved by X when the fused router supplies the schedule. "
        "Positive values favor adding X after the router change.",
        "",
        "| Input and layer | N0/F0 | NX/FX | X savings with native, µs | X savings with fused, µs "
        "| Interaction, µs [range] | Best correct prior router / tuned FX |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for workload, layer in sorted(
        {(r["kind"], r["layer"]) for r in summary if r["kind"] != "prefill64"}
    ):
        rs = {
            (r["base"], r["candidate"]): r
            for r in summary
            if r["kind"] == workload
            and r["layer"] == layer
            and r["mode"] == "graph"
            and r["clock"] == "event"
        }
        diff = [
            float(r["extra_X_saving_after_fusion_us"])
            for r in interactions
            if r["kind"] == workload
            and int(r["layer"]) == layer
            and r["clock"] == "event"
            and r["mode"] == "graph"
        ]
        best = rs.get(("best_router", "tuned/FX"))
        lines.append(
            f"| {workload} L{layer} | {value(rs['matched/N0', 'matched/F0'])} | "
            f"{value(rs['matched/NX', 'matched/FX'])} | "
            f"{rs['matched/N0', 'matched/NX']['saved_us']:+.1f} "
            f"| {rs['matched/F0', 'matched/FX']['saved_us']:+.1f} | {median(diff):+.1f} "
            f"[{min(diff):+.1f}, {max(diff):+.1f}] | {value(best) if best else 'ineligible'} |"
        )
    numerics = list(csv.DictReader((path / "numerics.csv").open(encoding="utf8")))
    failures = [r for r in numerics if r["passed"] == "False"]
    lines += [
        "",
        f"Across T8 and T64, {len(numerics) - len(failures):,} of "
        f"{len(numerics):,} routed arm/state checks passed. The changed-input numeric "
        "records include the original gates, BF16 bitwise outcomes and precise failure scope. "
        "[Numerical checks](numerics.csv)",
    ]
    lines += [
        "",
        "The routed-trials CSV records the five "
        "individual ratios, absolute latencies and signed microseconds. The interactions CSV "
        "contains the within-round difference of the two X savings. The fixed-mix CSV uses "
        "summed per-cell median latencies on the new T8 decode and prefill layer/group mix. "
        "The GPU event encloses the complete operator. The wall interval ends after "
        "synchronization. The diagnostic archive includes compiled PTX and SASS. "
        "Dynamic hardware counter data were unavailable.",
        "",
        "[Controlled timings](diagnostic.csv) · [Native comparisons](routed_trials.csv) · "
        "[Differences in savings](interactions.csv) · [Fixed mix](fixed_mix.csv) · "
        "[Real routing distributions](real_occupancy.csv)",
        "",
    ]
    (path / "MEASUREMENTS.md").write_text("\n".join(lines), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kind", choices=("tail", "persistent"), required=True)
    args = p.parse_args()
    a, b, out, summaries, agg = analyze(args.raw, args.out, args.kind)
    detailed_report(args.out, a, b, out, summaries, agg, args.kind, args.raw)
    print("archives", len(a["rows"]), len(b["rows"]), "diagnostic contrasts", len(out))
    for r in summaries:
        if (r["base"], r["candidate"]) in (
            ("matched/N0", "matched/NX"),
            ("matched/F0", "matched/FX"),
            ("strongest", "tuned/FX"),
            ("best_router", "tuned/FX"),
        ) and (r["clock"] == "event" and r["mode"] == "graph" and r["layer"] == 0):
            print(r)


if __name__ == "__main__":
    main()
