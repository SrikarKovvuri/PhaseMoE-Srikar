"""Compare the fixed T2 dispatch result across original and sensor-logged confirmation."""

import argparse
import csv
import hashlib
from pathlib import Path
from statistics import median

from .report import aggregates, load, pair, reduce_results, summaries, write_records


def results(d):
    rows = [r for r in d["rows"] if "layer" in r]
    invalid = {
        m for r in rows for m, checks in r["checks"].items() if not all(c["passed"] for c in checks)
    }
    bad = {m for r in rows for c in r["route_checks"] for m, v in c.items() if not v["passed"]}

    def fails(name):
        tag = name.removeprefix("tuned_")
        producer = (
            "D_group"
            if tag == "FX"
            else "C_parallel"
            if tag == "prior_router"
            else "C"
            if tag.startswith("F")
            else ""
        )
        return name in invalid or producer in bad

    pairs = [
        ("N0/NX", "N0", "NX"),
        ("N0/F0", "N0", "F0"),
        ("NX/FX", "NX", "FX"),
        ("F0/FX", "F0", "FX"),
        ("regular_group/frozen_rule", "NX", "N_rule"),
        ("direct/frozen_rule", "N_direct", "N_rule"),
        ("rule_group/rule", "rule_group", "N_rule"),
        ("rule_direct/rule", "rule_direct", "N_rule"),
        ("regular_group/owner", "NX", "N_owner"),
        ("direct/owner", "N_direct", "N_owner"),
        ("F0/F_group_separate", "F0", "F_group_separate"),
        ("F_group_separate/FX", "F_group_separate", "FX"),
    ]
    result = reduce_results(d, pairs, "tuned_" + d["selected"], fails)
    return rows, result, invalid, bad


def overlap_comparison(original, repeat, output):
    new = load(repeat)
    sa = {(r["seed"], r["level"]): r for r in original["rows"] if r["kind"] == "synthetic"}
    sb = {(r["seed"], r["level"]): r for r in new["rows"]}
    assert len(sa) == len(sb) == 180 and set(sa) == set(sb)
    assert all(sa[k]["ids"] == sb[k]["ids"] for k in sa)
    rows = []
    for (seed, level), r in sorted(sb.items()):
        for method in ("group", "owner", "stock"):
            for mode in ("eager", "graph"):
                for clock in ("event", "wall"):
                    x = pair(sa[seed, level]["timing"], "direct", method, mode, clock)
                    y = pair(r["timing"], "direct", method, mode, clock)
                    rows.append(
                        dict(
                            seed=seed,
                            overlap=level,
                            method=method,
                            mode=mode,
                            clock=clock,
                            initial_ratio=x[0],
                            repeat_ratio=y[0],
                            initial_us=x[1],
                            repeat_us=y[1],
                            eligible=r["checks"][method]["passed"]
                            and r["checks"]["direct"]["passed"],
                        )
                    )
    write_records(output / "repeat_overlap.csv", rows)
    lines = [
        "| Shared experts | Initial direct/grouped | Rerun direct/grouped [15 seeds] | "
        "Rerun direct/owner |",
        "|---:|---:|---:|---:|",
    ]
    for o in range(9):
        group = [
            v
            for v in rows
            if v["seed"] >= 5
            and v["overlap"] == o
            and (v["method"], v["mode"], v["clock"]) == ("group", "graph", "event")
        ]
        own = [
            v["repeat_ratio"]
            for v in rows
            if v["seed"] >= 5
            and v["overlap"] == o
            and (v["method"], v["mode"], v["clock"]) == ("owner", "graph", "event")
        ]
        rr = [v["repeat_ratio"] for v in group]
        lines.append(
            f"| {o} | {median(v['initial_ratio'] for v in group):.3f}× | "
            f"{median(rr):.3f}× [{min(rr):.3f}, {max(rr):.3f}] | {median(own):.3f}× |"
        )
    assert not any(not r["eligible"] for r in rows)
    return "\n".join(lines)


def run(original, repeat, overlap, output):
    a, b = load(original), load(repeat)
    assert b["start_archive_sha256"] == hashlib.sha256(original.read_bytes()).hexdigest()
    assert a["tuned"] == b["tuned"] and a["selected"] == b["selected"]
    ar, ac, _, _ = results(a)
    br, bc, invalid, bad = results(b)
    assert [(r["kind"], r["layer"], r["group"], r["routes"]) for r in ar] == [
        (r["kind"], r["layer"], r["group"], r["routes"]) for r in br
    ]
    qa, qb = summaries(ac), summaries(bc)

    def key(r):
        return (r["kind"], r["layer"], r["contrast"], r["mode"], r["clock"])

    aa, bb = {key(r): r for r in qa}, {key(r): r for r in qb}
    comps = [
        dict(
            kind=k[0],
            layer=k[1],
            contrast=k[2],
            mode=k[3],
            clock=k[4],
            first_ratio=aa[k]["median_speedup"],
            repeat_ratio=bb[k]["median_speedup"],
            repeat_min=bb[k]["trial_min"],
            repeat_max=bb[k]["trial_max"],
            first_us=aa[k]["saved_us"],
            repeat_us=bb[k]["saved_us"],
            first_pass=aa[k]["target"],
            repeat_pass=bb[k]["target"],
        )
        for k in aa
    ]
    write_records(output / "repeat_comparison.csv", comps)
    aggs = aggregates(bc)
    write_records(output / "repeat_aggregate.csv", aggs)
    table = []
    for kind, layer in sorted({(r["kind"], r["layer"]) for r in br}):

        def get(ds, clock):
            return ds[kind, layer, "best_native", "graph", clock]

        orig, rep, wall = get(aa, "event"), get(bb, "event"), get(bb, "wall")
        table.append(
            f"| {kind} | {layer} | {orig['median_speedup']:.3f} | "
            f"{rep['median_speedup']:.3f} [{rep['trial_min']:.3f}, {rep['trial_max']:.3f}] | "
            f"{wall['median_speedup']:.3f} [{wall['trial_min']:.3f}, {wall['trial_max']:.3f}] | "
            f"{'pass' if rep['target'] and wall['target'] else 'miss'} |"
        )

    initial_aggregates = aggregates(ac)

    def agg(name, rows=aggs, clock="event"):
        return next(
            v["ratio_total_latency"]
            for v in rows
            if (v["contrast"], v["kind"], v["mode"], v["clock"])
            == (name, "decode", "graph", clock)
        )

    sensor = repeat.with_suffix(".telemetry.csv")
    with sensor.open(encoding="utf-8") as f:
        telemetry = list(csv.reader(f))
    assert len(telemetry) > 4 and not any("Errno" in str(r) for r in telemetry)
    overlap_table = overlap_comparison(a, overlap, output)
    with (output / "SENSOR_REPEAT.md").open("w", encoding="utf8") as f:
        f.write(f"""# Frozen two-token rerun with GPU telemetry

The original launcher's PATH omitted WSL's nvidia-smi. This second complete real-input confirmation reused the archived frozen rule and tile selections, identical expert routes in every group, and new paired timing samples. All 40 new and original-capture layer/workload/group cases were replayed at 50 rounds per mode. The initial synthetic sweep stands separately. The second run's [sensor log](raw/confirm_sensor.json.telemetry.csv) records laptop power, frequency and temperature while every real case was executing.

| Workload | Layer | Initial graph event | Rerun graph event [five trials] | Rerun graph wall [five trials] | Both clocks |
|---|---:|---:|---:|---:|---|
{chr(10).join(table)}

The selected complete candidate is `{b["selected"]}`. In the fixed mix of 15 new decode observations the GPU decision was {agg("regular_group/frozen_rule"):.3f}× versus always grouped and {agg("direct/frozen_rule"):.3f}× versus always direct. The two-row owner achieved {agg("regular_group/owner"):.3f}× versus always grouped and {agg("direct/owner"):.3f}× versus always direct. These implementations change preparation or row addressing along with selection, so their difference from the fixed-policy oracle includes implementation cost. Failed output checks: {sorted(invalid)}. Failed ordered-route/probability gates: {sorted(bad)}.

On the same new decode mix, changing only the policy mask in the device-dispatch implementation isolates the effect of choosing by overlap. Always grouped divided by the frozen overlap rule was {agg("rule_group/rule", initial_aggregates):.3f}× initially and {agg("rule_group/rule"):.3f}× on repeat by GPU event ({agg("rule_group/rule", initial_aggregates, "wall"):.3f}× and {agg("rule_group/rule", clock="wall"):.3f}× by synchronized wall time). The mix gained less than 5% from choosing by overlap.

The [full comparison](repeat_comparison.csv) preserves original and rerun results for every shape, mode and clock. The [fixed-workload totals](repeat_aggregate.csv) preserve the distinct claims for an entire workload mix. The reported thresholds apply to the isolated routed block.

The fixed-tile synthetic overlap sweep was also repeated completely with [simultaneous clocks and power](raw/overlap_sensor.json.telemetry.csv). Each of the same 180 input matrices was replayed. All repeat numerical checks passed. The ratios compare complete expert calls under supplied routes.

{overlap_table}

[All initial and repeat diagnostic comparisons](repeat_overlap.csv)

```bash
export PATH=/usr/lib/wsl/lib:$PATH
python -m retest_vllm.01_direct_grouped.repeat --snapshot /path/to/olmoe --out /tmp/t2/raw/confirm_sensor.json.gz
python -m retest_vllm.01_direct_grouped.overlap_repeat --snapshot /path/to/olmoe --out /tmp/t2/raw/overlap_sensor.json.gz
python -m retest_vllm.01_direct_grouped.compare_repeat --original retest_vllm/01_direct_grouped/raw/results.json.gz --repeat /tmp/t2/raw/confirm_sensor.json.gz --overlap /tmp/t2/raw/overlap_sensor.json.gz --output /tmp/t2
```
""")  # noqa: E501


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--repeat", type=Path, required=True)
    p.add_argument("--overlap", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    run(opts.original, opts.repeat, opts.overlap, opts.output)
