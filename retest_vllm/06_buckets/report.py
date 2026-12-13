"""Paired bucket FC2 summaries and free complete-block four-cell diagnostics."""

import argparse
import importlib
import json
from pathlib import Path
from statistics import median

R = importlib.import_module("retest_vllm.05_metadata.report")
HERE = Path(__file__).resolve().parent


def stage_valid(r, k):
    q = r["checks"][k]
    return q["native"]["passed"] and q["reference"]["passed"] and q["replay"]


def collect(data):
    rows = []
    for r in data["rows"]:
        for mode in ("graph", "eager"):
            for clock in ("event", "wall"):
                sm = R.samples(r, mode, clock)
                for a, b in (("A", "B"), ("B", "C"), ("A", "C")):
                    R.pair(
                        rows,
                        r["workload"],
                        "stage/" + a + "/" + b,
                        r["seed"],
                        mode,
                        clock,
                        sm,
                        a,
                        b,
                        stage_valid(r, a) and stage_valid(r, b),
                    )
    for r in data["real"]:
        task = f"{r['kind']}/L{r['layer']}"
        valid = {}
        for k, ck in r["checks"].items():
            router = "fused" if "fused/" in k else ("packed" if k == "packed" else None)
            routes = all(c["exact"] and c["weights"] for c in r["routes"].get(router, []))
            valid[k] = routes and all(
                all(c[t]["passed"] for t in ("native", "reference", "eager_reference"))
                and c["replay"]
                for c in ck
            )
        for mode in ("graph", "eager"):
            for clock in ("event", "wall"):
                sm = R.samples(r, mode, clock)
                for pre in ("", "tuned/"):
                    for a, b in (("A", "B"), ("B", "C"), ("A", "C")):
                        keys = [
                            pre + rt + "/" + method
                            for rt, method in [
                                ("native", a),
                                ("native", b),
                                ("fused", a),
                                ("fused", b),
                            ]
                        ]
                        R.factorial(
                            rows, task, pre + a + "_" + b, r["group"], mode, clock, sm, *keys, valid
                        )
                for rt in ("native", "fused"):
                    for m in "ABC":
                        k = rt + "/" + m
                        R.pair(
                            rows,
                            task,
                            "stock/" + k,
                            r["group"],
                            mode,
                            clock,
                            sm,
                            rt + "/stock",
                            k,
                            valid[k] and valid[rt + "/stock"],
                        )
                for tag, choices in [("native", R.NATIVES), ("router", ["fused/stock", "packed"])]:
                    for key in ("native", "fused"):
                        for m in "ABC":
                            k = "tuned/" + key + "/" + m
                            eligible = [i for i in choices if valid[i]]
                            R.pair(
                                rows,
                                task,
                                tag + "/" + k,
                                r["group"],
                                mode,
                                clock,
                                sm,
                                eligible,
                                k,
                                valid[k],
                            )
    return rows


def text(data, summary):
    tbl = {(r["workload"], r["comparison"], r["mode"], r["clock"]): r for r in summary}
    rows = [
        "# Does separating expert-count buckets help with vLLM’s FC2?",
        "",
        (
            "A executes every expert in one tightly bounded native grouped launch. B "
            "splits the same assignments into one launch per nonempty occupancy using "
            "A’s configuration. C uses the same launch sequence with individually "
            "trained configurations. All three consume identical expert weights, "
            "activations, selected probabilities and original slot destinations. All "
            "metadata construction is free for these comparisons."
        ),
        "",
        (
            "| Routed-ID diagnostic | Active experts | Buckets / launches B or C | "
            "A / B / C event, µs | A/B | B/C | A/C "
            "graph event | A/C graph wall |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for w in sorted({r["workload"] for r in data["rows"]}):
        first = next(r for r in data["rows"] if r["workload"] == w)
        n = len(first["configs"][1])
        group = [r for r in data["rows"] if r["workload"] == w]
        times = [median(median(R.samples(r, "graph", "event")[k]) for r in group) for k in "ABC"]
        cells = [
            R.display(tbl[w, "stage/" + a, "graph", c])
            for a, c in [("A/B", "event"), ("B/C", "event"), ("A/C", "event"), ("A/C", "wall")]
        ]
        timing = " / ".join(f"{v:.1f}" for v in times)
        active = sum(c > 0 for c in first["counts"])
        rows.append("| " + " | ".join([w, str(active), str(n), timing, *cells]) + " |")
    rows += [
        "",
        (
            "Cells show median within-round speedup [trial range], then median signed "
            "µs per batch. The first three archived synthetic cases reuse the exact "
            "original route generators. The six captured ID matrices are first-layer "
            "prefill route replays with independently generated FC2 activations. New "
            "free-control mixtures cover permutations 5–19. Timing seeds on an old "
            "trace are repeated observations of that trace."
        ),
        "",
        (
            "| Actual routed inputs | Native A/C | Fused A/C | Interaction, µs | "
            "Strongest native / tuned fused C, free | Prior router / tuned fused C, "
            "free |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    tasks = sorted({f"{r['kind']}/L{r['layer']}" for r in data["real"]})
    for w in tasks:
        keys = [
            "A_C/N0/NX",
            "A_C/F0/FX",
            "A_C/interaction",
            "native/tuned/fused/C",
            "router/tuned/fused/C",
        ]
        cells = [
            R.display(tbl[w, k, "graph", "event"])
            if (w, k, "graph", "event") in tbl
            else "ineligible"
            for k in keys
        ]
        rows.append("| " + " | ".join([w, *cells]) + " |")

    def pass_both(w, k):
        return all(tbl[w, k, "graph", c]["practical"] for c in ("event", "wall"))

    head = [w for w in tasks if pass_both(w, "A_C/F0/FX") or pass_both(w, "A_C/N0/NX")]
    stage = [w for w in sorted({r["workload"] for r in data["rows"]}) if pass_both(w, "stage/A/C")]
    rows.extend(
        [
            "",
            "## Decision",
            "",
            f"Specialized buckets beat the one-launch free-control practicality target on {', '.join(stage) if stage else 'none of the stage workloads'}.",  # noqa: E501
            f"Within complete routed blocks, buckets reached 1.05× for all five graph-event and graph-wall trials on {', '.join(head) if head else 'none of the tested workload/layer combinations'} when compared to one tightly bounded FC2 launch. A live runtime also pays to form buckets and dispatch. Production comparisons with free metadata are optimistic bounds.",  # noqa: E501
            "",
            (
                "Native and fused real arms execute the live router, FC1, activation, FC2 "
                "and original BF16 reduction. The public preparation or fused native "
                "writer runs for FC1 in every case. Only FC2 gets free descriptors. "
                "Captured graph checks also replay rotated token rows after refreshing "
                "each descriptor outside timing. These free descriptors depend on the "
                "actual input. A keeps the stock vLLM kernel and tightens the bound to "
                "the number of used tiles, distinguishing bucketing from eliminating "
                "empty grid work. Input rows never move. The original stock grid, "
                "unchanged vendor controls and packed reader are measured separately."
            ),
            "",
            (
                "All FC2 methods used the same BF16 vLLM grouped family and M16 tile "
                "height. Development tuning swept the same candidate set at every "
                "bucket’s actual token count and number of experts. Whole-mix A was tuned "
                "independently. Additional complete-method trials independently selected "
                "FC1 tiles with the same budget on two development groups, then froze "
                "them. See the CSVs for both clocks, execution modes, signed interaction "
                "and independent validity checks. Positive interaction means the savings "
                "from C over A were greater with router fusion."
            ),
            "",
            (
                "[All controlled comparisons](summary.csv) · [Paired trial "
                "summaries](trials.csv) · [Raw timing, telemetry and choices](raw) · "
                "[Prior grouped-bucketing "
                "experiment](../../mixed_batch_bucketing/README.md)"
            ),
            "",
            "```bash",
            'python -m retest_vllm.06_buckets.run train --snapshot "$SNAP" --out "$OUT/buckets"',
            'python -m retest_vllm.06_buckets.run confirm --snapshot "$SNAP" --out "$OUT/buckets"',
            (
                "python -m retest_vllm.06_buckets.report --raw "
                '"$OUT/buckets/confirm.json.gz" --out "$OUT/report"'
            ),
            "```",
            "",
        ]
    )
    old_path = HERE.parents[1] / "mixed_batch_bucketing/results/summary.json"
    previous = json.loads(old_path.read_text(encoding="utf-8"))["workloads"]
    more = [
        "",
        "## Comparison with the earlier kernel family",
        "",
        "The archived run used the PhaseMoE grouped down kernel in eager mode. "
        "The comparisons below use eager synchronized wall time in both studies. "
        "The route is the same. The kernel, activation layout and trained weights differ.",
        "",
        "| Archived route | Earlier A/C | vLLM reader A/C | Buckets using A's configuration |",
        "|---|---:|---:|---:|",
    ]
    for old in previous:
        k = old["name"]
        rr = next(r for r in data["rows"] if r["workload"] == k)
        same = sum(c == rr["configs"][0][0] for c in rr["configs"][2])
        new = tbl[k, "stage/A/C", "eager", "wall"]["speedup"]
        more.append(
            f"| {k} | {old['wall']['A/C']['median']:.3f}× | {new:.3f}× | "
            f"{same}/{len(rr['configs'][2])} |"
        )
    margins = [
        "",
        "## Free construction budget",
        "",
        "Each row gives the smallest within-trial median signed A−C on each graph clock, "
        "followed by the smallest A/1.05−C. A positive first pair leaves time to break "
        "even in every group. A positive second pair leaves time to retain 1.05×. "
        "Timings are microseconds per batch. Injected routes measure FC2 alone.",
        "",
        "| Workload | Scope | Break even, event / wall | Retain 1.05×, event / wall |",
        "|---|---|---:|---:|",
    ]
    tests = [(w, "FC2", "stage/A/C") for w in sorted({r["workload"] for r in data["rows"]})] + [
        (w, rt, "A_C/" + cmp)
        for w in tasks
        for rt, cmp in (("Native full", "N0/NX"), ("Fused full", "F0/FX"))
    ]
    positive = []
    for w, scope, key in tests:
        event, wall = [tbl[w, key, "graph", c] for c in ("event", "wall")]
        if not event["valid"] or not wall["valid"]:
            margins.append(f"| {w} | {scope} | ineligible | ineligible |")
            continue
        if min(event["min_us"], wall["min_us"]) > 0:
            positive.append(f"{w} ({scope})")
        margins.append(
            f"| {w} | {scope} | {event['min_us']:+.2f} / {wall['min_us']:+.2f} | "
            f"{event['min_budget_at_105_us']:+.2f} / {wall['min_budget_at_105_us']:+.2f} |"
        )
    conclusion = ", ".join(positive) if positive else "none of the tested cases"
    margins += ["", f"Five-trial positive break-even headroom on both clocks: {conclusion}."]
    if not positive:
        margins.append(
            "These free descriptors leave no repeatable budget to construct occupancy "
            "buckets online on the tested requests. The experiment stopped after free construction."
        )
    return "\n".join(rows + margins + more + [""])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=HERE / "raw/confirm.json.gz")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    d = R.read(args.raw)
    rr = collect(d)
    ss = R.summarize(rr)
    args.out.mkdir(exist_ok=True, parents=True)
    R.csvout(args.out / "trials.csv", rr)
    R.csvout(args.out / "summary.csv", ss)
    R.csvout(args.out / "fixed_mix.csv", R.mix_summary(rr))
    launches = [act for row in d["rows"] if "trace" in row for act in R.launch_rows(row["trace"])]
    for workload in ("requested", "homogeneous"):
        for rep in range(4):
            signatures = {}
            for label in "ABC":
                arm = workload + "/" + label
                seq = [r for r in launches if r["arm"] == arm and r["rep"] == rep]
                expected = 4 if workload == "requested" and label != "A" else 1
                if len(seq) != expected or any("fused_moe_kernel" not in r["kernel"] for r in seq):
                    raise ValueError(f"Unexpected native reader census for {arm}, repeat {rep}")
                signatures[label] = [(r["kernel"], r["grid"]) for r in seq]
            if workload == "homogeneous" and signatures["A"] != signatures["B"]:
                raise ValueError("Homogeneous A/B launched different native kernels or grids")
    R.csvout(args.out / "launches.csv", launches)
    (args.out / "README.md").write_text(
        text(d, ss) + R.sample_conditions(args.raw), encoding="utf8"
    )
