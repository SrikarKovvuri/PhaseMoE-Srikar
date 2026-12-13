"""Audit held-out coverage and export per-workload latency, repeatability and decision quality."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read(path):
    with gzip.open(path, "rt") as f:
        run = json.load(f)
    if run["status"] != "complete":
        raise ValueError(f"Incomplete run at {path}")
    return run


def by_trial(row, prefix, clock):
    samples = row["timing"]["samples_us"]
    times = {
        k: median(samples[prefix + k][clock]) for k in ("B", "F", "D", "P") if prefix + k in samples
    }
    times["B0"] = median(samples["B0"][clock])
    return times


def summarize(run):
    table, overview = [], {}
    grouped = defaultdict(list)
    math_fail, total, bitwise = 0, 0, 0
    for row in run["rows"]:
        grouped[(row["t"], row["kind"])].append(row)
        for checks in row["checks"].values():
            for c in checks.values():
                assert c["original"]["passed"] and c["staged"]["passed"]
                math_fail += not c["math"]["passed"]
                bitwise += c["bitwise_original"]
                total += 1
    overview["correctness"] = dict(checks=total, bitwise_original=bitwise, math_failures=math_fail)
    overview["sizes"] = sorted({t for t, _ in grouped})
    overview["seeds"] = sorted({r["seed"] for r in run["rows"]})
    overview["workloads"] = len(grouped)
    if run.get("real_capture"):
        overview["capture"] = run["real_capture"]
        overview["distinct_decode_checks"] = {
            kind: {
                "original_vs_math": trials[0]["checks"]["0"]["B"]["math"],
                "grouped_vs_transformers": trials[0]["checks"]["0"]["B"]["transformers_cpu_output"],
                "native_weights_grouped_vs_transformers": trials[0][
                    "native_probabilities_grouped_vs_transformers"
                ],
            }
            for (_, kind), trials in sorted(grouped.items())
        }
    for mode, pre in (("eager", ""), ("graph", "graph_")):
        for clock in ("event", "wall"):
            values = []
            for (t, kind), rows in sorted(grouped.items()):
                rows = sorted(rows, key=lambda row: row["seed"])
                trials = [by_trial(row, pre, clock) for row in rows]
                active = [o["active_experts"] for r in rows for o in r["occupancy"]]
                summary = dict(
                    T=t,
                    kind=kind,
                    mode=mode,
                    clock=clock,
                    active_min=min(active),
                    active_max=max(active),
                    trials=len(trials),
                )
                for k in ("B0", "B", "F", "D", "P"):
                    present = k in trials[0]
                    summary[k + "_us"] = median(v[k] for v in trials) if present else None
                    gains = [v["B"] / v[k] for v in trials] if present else []
                    for name, fn in (("median", median), ("min", min), ("max", max)):
                        summary["B_over_" + k + "_" + name] = fn(gains) if gains else None
                summary["B_minus_P_us"] = median(v["B"] - v["P"] for v in trials)
                ratios = [v["P"] / min(v[k] for k in ("B", "F", "D") if k in v) for v in trials]
                summary["P_over_oracle"] = median(ratios)
                table.append(summary)
                values.append((t, kind, trials, summary))

            def aggregation(domain):
                rates = [
                    dict(t=t, kind=kind, **{k: v / vs["B"] for k, v in vs.items()})
                    for t, kind, trials, _ in domain
                    for vs in trials
                ]
                fixed = {
                    k: mean(x[k] for x in rates)
                    for k in ("B", "F", "D")
                    if all(k in x for x in rates)
                }
                by_t = defaultdict(list)
                by_route = defaultdict(list)
                for row in rates:
                    by_t[row["t"]].append(row)
                    by_route[(row["t"], row["kind"])].append(row)

                def retrospective(groups):
                    return sum(
                        len(rs)
                        * min(
                            mean(row[k] for row in rs)
                            for k in ("B", "F", "D")
                            if all(k in row for row in rs)
                        )
                        for rs in groups.values()
                    ) / len(rates)

                per_t, per_route = retrospective(by_t), retrospective(by_route)
                oracle = mean(min(r[k] for k in ("B", "F", "D") if k in r) for r in rates)
                policy = mean(r["P"] for r in rates)
                return dict(
                    rows=len(rates),
                    fixed=fixed,
                    measured_policy=policy,
                    best_fixed_over_P=min(fixed.values()) / policy,
                    B0_over_P=mean(r["B0"] for r in rates) / policy,
                    oracle=oracle,
                    P_over_oracle=policy / oracle,
                    descriptive_T_oracle=per_t,
                    descriptive_route_oracle=per_route,
                    T_oracle_over_route_oracle=per_t / per_route,
                    repeatable_P_win_counts={
                        str(q): sum(s["B_over_P_min"] >= q for *_, s in domain)
                        for q in (1.05, 1.10, 1.25)
                    },
                    repeatable_P_slowdowns=sum(s["B_over_P_max"] <= 1 / 1.05 for *_, s in domain),
                )

            overview[mode + "_" + clock] = {
                "all": aggregation(values),
                "shared_direct_domain": aggregation([v for v in values if "D" in v[2][0]]),
            }
    return table, overview


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    table, report = summarize(read(args.raw))
    args.directory.mkdir(parents=True, exist_ok=True)
    with (args.directory / "workloads.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    (args.directory / "decision.json").write_text(json.dumps(report, indent=2) + "\n")
