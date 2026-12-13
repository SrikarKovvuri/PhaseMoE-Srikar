"""Reduce randomized round pairs before summarizing request groups or diagnostic seeds."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

NATIVE = (
    "functional_default",
    "functional_tuned",
    "model_default",
    "model_tuned",
    "model_equal_budget",
)


def load(path):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    assert d["status"] == "complete"
    return d


def pair(tm, base, candidate, mode, clk):
    vals = tm["samples_us"]
    x = vals[base + "/" + mode][clk]
    y = vals[candidate + "/" + mode][clk]
    assert len(x) == len(y) == len(tm["orders"])
    return (
        median(a / b for a, b in zip(x, y)),
        median(a - b for a, b in zip(x, y)),
        median(x),
        median(y),
    )


def write_records(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def traces(d, out, baseline):
    """Guard markers isolate four replays per arm; verify both expert grid signatures."""
    tr = d["trace"]
    seq = {}
    for event in tr["schedule"]:
        markers = [
            e
            for e in tr["events"]
            if e["name"].startswith("_profile_guard_") and e["grid"][0] == event["tag"]
        ]
        assert [m["name"] for m in markers] == ["_profile_guard_open", "_profile_guard_close"]
        start = markers[0]["ts_us"] + markers[0]["dur_us"]
        end = markers[1]["ts_us"]
        active = [
            e
            for e in tr["events"]
            if start - 0.05 <= e["ts_us"] < end and not e["name"].startswith("_profile_guard_")
        ]
        assert all(e["stream"] == markers[0]["stream"] for e in active)
        sig = [(e["name"], e["grid"]) for e in active]
        assert seq.setdefault(event["method"], sig) == sig
    base = [v for v in seq[baseline] if "fused_moe_kernel" in v[0]]
    assert len(base) == 2
    result = []
    for name, entries in seq.items():
        dense = [v for v in entries if "fused_moe_kernel" in v[0]]
        assert dense == base, (name, dense, base)
        if baseline == "N_stock":
            assert (
                entries[entries.index(dense[0]) + 1]
                == seq[baseline][seq[baseline].index(base[0]) + 1]
            )
        if name == "N_direct":
            assert entries == seq[baseline]
        result.append(
            dict(
                method=name,
                launches=len(entries),
                gate_up_grid=json.dumps(dense[0][1]),
                down_grid=json.dumps(dense[1][1]),
                kernels=json.dumps(entries),
            )
        )
    write_records(out / "launches.csv", result)


def reduce_results(d, pairs, selected, local_fail):
    real = [r for r in d["rows"] if r.get("layer") is not None]
    out = []
    for row in real:
        tm = row["timing"]
        for mode in ("graph", "eager"):
            for clk in ("event", "wall"):
                compared = [
                    *pairs,
                    ("best_native", "strongest_native", selected),
                    ("prior_router", "prior_router", selected),
                ]
                secondary = sorted(
                    k.removesuffix("/" + mode)
                    for k in tm["samples_us"]
                    if k.startswith("tuned_") and k.endswith("/" + mode)
                )
                eligible_routers = [
                    k
                    for k in ("prior_router", "tuned_F0", "tuned_F_stock")
                    if k + "/" + mode in tm["samples_us"] and not local_fail(k)
                ]
                if eligible_routers:
                    fastest = min(
                        eligible_routers, key=lambda k: pair(tm, k, selected, mode, clk)[0]
                    )
                    compared.append(("best_eligible_router", fastest, selected))
                compared.extend(
                    ("native/" + k, "strongest_native", k) for k in secondary if k != selected
                )
                for label, base, cand in compared:
                    if base == "strongest_native":
                        base = min(NATIVE, key=lambda k: pair(tm, k, cand, mode, clk)[0])
                    ratio, delta, x, y = pair(tm, base, cand, mode, clk)
                    ok = not (local_fail(base) or local_fail(cand))
                    out.append(
                        dict(
                            kind=row["kind"],
                            layer=row["layer"],
                            group=row["group"],
                            step=row["step"],
                            contrast=label,
                            base=base,
                            candidate=cand,
                            mode=mode,
                            clock=clk,
                            baseline_us=x,
                            candidate_us=y,
                            speedup=ratio,
                            saved_us=delta,
                            eligible=ok,
                        )
                    )
    return out


def summaries(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["kind"], r["layer"], r["contrast"], r["mode"], r["clock"]].append(r)
    results = []
    for (kind, layer, contrast, mode, clock), group in groups.items():
        speed = [r["speedup"] for r in group]
        assert len(group) == 5
        ok = all(r["eligible"] for r in group)
        results.append(
            dict(
                kind=kind,
                layer=layer,
                contrast=contrast,
                mode=mode,
                clock=clock,
                median_speedup=median(speed),
                trial_min=min(speed),
                trial_max=max(speed),
                saved_us=median(r["saved_us"] for r in group),
                eligible=ok,
                target=ok and min(speed) >= 1.05,
            )
        )
    return results


def interactions(d, n0, nx, f0, fx):
    out = []
    for r in d["rows"]:
        if r.get("layer") is None:
            continue
        for mode in ("graph", "eager"):
            for clk in ("event", "wall"):
                s = r["timing"]["samples_us"]
                arrays = [s[k + "/" + mode][clk] for k in (n0, nx, f0, fx)]
                v = [(c - d_) - (a - b) for a, b, c, d_ in zip(*arrays)]
                out.append(
                    dict(
                        kind=r["kind"],
                        layer=r["layer"],
                        group=r["group"],
                        mode=mode,
                        clock=clk,
                        fused_x_saving_minus_native_x_saving_us=median(v),
                    )
                )
    return out


def aggregates(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] in ("decode", "prefill"):
            groups[r["kind"], r["contrast"], r["mode"], r["clock"]].append(r)
    return [
        dict(
            kind=k[0],
            contrast=k[1],
            mode=k[2],
            clock=k[3],
            blocks=len(rs),
            ratio_total_latency=sum(r["baseline_us"] for r in rs)
            / sum(r["candidate_us"] for r in rs),
            eligible=all(r["eligible"] for r in rs),
        )
        for k, rs in groups.items()
    ]


def outcome(out, d, rows, summary, inter):
    write_records(out / "trials.csv", rows)
    write_records(out / "summary.csv", summary)
    write_records(out / "interactions.csv", inter)
    write_records(out / "aggregate.csv", aggregates(rows))
    real = [r for r in d["rows"] if r.get("layer") is not None]
    cols = [
        "Workload",
        "Layer",
        "Effect with native routing",
        "Increment after fusion",
        "Against five native controls",
        "Against prior router",
        "Production target (GPU / wall)",
    ]
    lines = ["| " + " | ".join(cols) + " |", "|---|---:|---:|---:|---:|---:|---|"]
    for kind, layer in sorted({(r["kind"], r["layer"]) for r in real}):

        def find(contrast, clk="event"):
            return next(
                r
                for r in summary
                if (r["kind"], r["layer"], r["contrast"], r["mode"], r["clock"])
                == (kind, layer, contrast, "graph", clk)
            )

        def format_(z):
            return f"{z['median_speedup']:.3f}× ({z['saved_us']:+.0f} µs)"

        n = find("best_native")
        wall = find("best_native", "wall")
        marks = " / ".join("pass" if r["target"] else "miss" for r in (n, wall))
        lines.append(
            f"| {kind} | {layer} | {format_(find('N0/NX'))} | {format_(find('F0/FX'))} | "
            f"{format_(n)} [{n['trial_min']:.3f}, {n['trial_max']:.3f}] | "
            f"{format_(find('prior_router'))} | {marks} |"
        )
    return "\n".join(lines)


def direct(d, out):
    traces(d, out, "N0")
    real = [r for r in d["rows"] if r.get("layer") is not None]
    diag = [r for r in d["rows"] if r["kind"] == "synthetic"]
    failed = {m for r in real for m, cs in r["checks"].items() if not all(s["passed"] for s in cs)}
    bad_routes = {
        m for r in real for c in r["route_checks"] for m, v in c.items() if not v["passed"]
    }
    bad_diag = {m for r in diag for m, v in r["checks"].items() if not v["passed"]}

    def fails(name):
        core = name.removeprefix("tuned_")
        producer = (
            "D_group"
            if core == "FX"
            else "C"
            if core.startswith("F")
            else "C_parallel"
            if core == "prior_router"
            else ""
        )
        return name in failed or producer in bad_routes or ("owner" in core and "owner" in bad_diag)

    pairs = [
        ("N0/NX", "N0", "NX"),
        ("F0/FX", "F0", "FX"),
        ("N0/F0", "N0", "F0"),
        ("NX/FX", "NX", "FX"),
        ("F0/F_group_separate", "F0", "F_group_separate"),
        ("F_group_separate/FX", "F_group_separate", "FX"),
        ("group/owner", "NX", "N_owner"),
        ("direct/owner", "N_direct", "N_owner"),
        ("group/frozen_rule", "NX", "N_rule"),
        ("direct/frozen_rule", "N_direct", "N_rule"),
        ("stock/forced_direct", "N0", "N_direct"),
        ("rule_direct/rule", "rule_direct", "N_rule"),
        ("rule_group/rule", "rule_group", "N_rule"),
    ]
    selected = "tuned_" + d["selected"]
    rows = reduce_results(d, pairs, selected, fails)
    summary = summaries(rows)
    table = outcome(out, d, rows, summary, interactions(d, "N0", "NX", "F0", "FX"))
    points = []
    for r in diag:
        for method in ("group", "owner", "stock"):
            for mode in ("graph", "eager"):
                for clk in ("event", "wall"):
                    v = pair(r["timing"], "direct", method, mode, clk)
                    points.append(
                        dict(
                            seed=r["seed"],
                            overlap=r["level"],
                            method=method,
                            mode=mode,
                            clock=clk,
                            direct_us=v[2],
                            method_us=v[3],
                            direct_over_method=v[0],
                            saved_us=v[1],
                        )
                    )
    write_records(out / "diagnostic.csv", points)
    stages = []
    for r in real:
        for method in ("group", "owner", "rule", "stock"):
            for mode in ("graph", "eager"):
                for clk in ("event", "wall"):
                    z = pair(r["stage"], "direct", method, mode, clk)
                    stages.append(
                        dict(
                            kind=r["kind"],
                            layer=r["layer"],
                            group=r["group"],
                            mode=mode,
                            clock=clk,
                            method=method,
                            direct_us=z[2],
                            method_us=z[3],
                            direct_over_method=z[0],
                            saved_us=z[1],
                        )
                    )
    write_records(out / "stage.csv", stages)
    lines = []
    for o in range(9):
        vals = {
            k: [
                r["direct_over_method"]
                for r in points
                if r["overlap"] == o
                and r["seed"] >= 5
                and r["mode"] == "graph"
                and r["clock"] == "event"
                and r["method"] == k
            ]
            for k in ("group", "owner")
        }
        lines.append(
            f"| {o} | {median(vals['group']):.3f} [{min(vals['group']):.3f}, "
            f"{max(vals['group']):.3f}] | {median(vals['owner']):.3f} | "
            f"{d['dev_overlap_rule'][str(o)]} |"
        )
    wins = {k: 0 for k in ("group", "direct")}
    oracle = []
    for r in real:
        if r["kind"] != "decode":
            continue
        tm = r["timing"]
        _, _, x, y = pair(tm, "N_direct", "NX", "graph", "event")
        wins["group" if y < x else "direct"] += 1
        oracle.append((x, y))
    oracle_ratio = min(sum(x for x, y in oracle), sum(y for x, y in oracle)) / sum(
        min(x, y) for x, y in oracle
    )
    extra = out / "README.md"
    extra.write_text(
        f"""# Two-token direct, grouped and owner execution

The development requests selected **always {d["frozen_constant"]}** as the fixed dispatch policy. On 15 new held-out decode layer/batch observations grouped execution won {wins["group"]}, direct won {wins["direct"]}. The ratio of the better fixed policy’s total GPU time to an oracle choosing the lower per-case median was {oracle_ratio:.3f}×. Each observation uses one actual two-request pair and one of four genuine decode steps. The 15 observations reuse the five request groups across three layers.

## Complete routed blocks

The [sensor-logged confirmation](SENSOR_REPEAT.md) compares independent repeats of the complete real and synthetic measurements with the initial measurements below.

The seven downstream tile configurations were swept for every complete strategy on development prefill/decode. The separately selected complete strategy was `{selected}`. The increment column compares the matched fused direct router with that same projection/selection algorithm generating a grouped schedule. The next two columns use the frozen tuned candidate. All times include allocation, metadata, both expert GEMMs and combine. Ratios use CUDA Graph GPU events. The final column requires 1.05× on every trial against all five unchanged native alternatives and numerical eligibility.

{table}

## Controlled synthetic overlap

Ratios divide direct latency by the variant latency, including preparation, both actual vLLM expert GEMMs, SwiGLU and combination, with fixed activations and probabilities. The range spans 15 held-out permutations. These permutations represent expert relabelings and slot shuffles, not different requests.

| Shared experts | Direct/grouped median [range] | Direct/two-row owner | Frozen device decision |
|---:|---:|---:|---|
{chr(10).join(lines)}

The owner patches the original Triton row-address prefix in both projections. The first token’s slot owning a shared expert also computes its partner’s original row; the second token’s duplicate tile exits. The overlap policy computes a GPU-resident mask, emits either direct or grouped metadata, and branches on that device decision inside both GEMMs. `rule_direct` and `rule_group` run that same implementation with constant policies. Its charged implementation includes every launch, metadata write and GEMM read. Both original fixed policies retain their native preparation. The oracle above is diagnostic only.

Direct execution accepts flattened IDs, so F0 uses fused projection/selection plus direct assignment. FX emits the native grouped schedule during that same projection/selection. `F_group_separate` forces grouping with the original standalone native builder after F0, holding the router fixed for the direct-versus-grouped effect. `F_group_separate/FX` isolates the change in schedule construction in grouped execution. `F_owner` consumes original flattened IDs with the owner reader. The specialized reader cannot consume the grouped schedule unchanged.

Failed real-arm checks: {sorted(failed)}. Failed producer gates: {sorted(bad_routes)}. Failed synthetic checks: {sorted(bad_diag)}. All comparisons and signed per-round microsecond interactions are in [trials](trials.csv), [summary](summary.csv), [interactions](interactions.csv), [fixed-mix totals](aggregate.csv), and [diagnostic observations](diagnostic.csv). Fixed mixes weight each of the 15 new decode or prefill layer/request-group cells once. For regular clock variability [raw measurements](raw/results.json.gz) include both clocks, both modes, 50 paired rounds per real trial, changed-input graph checks, route census and profiler traces. The known T1 failure is outside these T2 runs.

```bash
python -m retest_vllm.01_direct_grouped.run --snapshot /path/to/olmoe --out /tmp/direct/raw/results.json.gz
python -m retest_vllm.01_direct_grouped.report --raw /tmp/direct/raw/results.json.gz --output /tmp/direct
```
""",  # noqa: E501
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    direct(load(a.raw), a.output)
