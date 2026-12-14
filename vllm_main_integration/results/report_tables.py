"""Tabulate frozen winners, both graph clocks, and within-round sensitivity from processed CSVs."""

import argparse
from pathlib import Path
from statistics import median

import pandas as pd

from .reduce import ROOT, write


def report_tables(processed, raw):
    latency = pd.read_csv(processed / "latencies.csv")
    pairs = pd.read_csv(processed / "paired.csv")
    graph = pairs[(pairs["mode"] == "graph") & (pairs.contrast == "strongest/frozen")]
    primary = []
    for (workload, layer, t), group in graph.groupby(["workload", "layer", "live_t"]):
        gates = {}
        result = dict(workload=workload, layer=layer, tokens=t)
        for clock, samples in group.groupby("clock"):
            assert len(samples) == 5 and set(samples.group) == set(range(2, 7))
            selected = samples.candidate.unique()
            assert len(selected) == 1
            arm = selected[0]
            cells = latency[
                (latency.workload == workload)
                & (latency.layer == layer)
                & (latency.live_t == t)
                & (latency["mode"] == "graph")
                & (latency.clock == clock)
            ]
            result["frozen_candidate"] = arm
            result["eligible"] = samples.eligible.all()
            result[clock + "_strongest_stock_us"] = median(samples.baseline_us)
            result[clock + "_frozen_us"] = median(samples.candidate_us)
            for name in ("B", "D_parallel", "tuned_B", "tuned_D"):
                result[clock + "_" + name + "_us"] = cells[cells.arm == name].median_us.median()
            for q, name in [(0, "min"), (0.5, "median"), (1, "max")]:
                result[clock + "_" + name + "_ratio"] = samples.speedup.quantile(q)
            result[clock + "_saved_us"] = median(samples.saved_us)
            result[clock + "_first_half_ratio"] = median(samples.first_half_speedup)
            result[clock + "_second_half_ratio"] = median(samples.second_half_speedup)
            result[clock + "_native_controls"] = ",".join(samples.sort_values("group").base)
            gates[clock] = set(samples.loc[samples.eligible & (samples.speedup >= 1.05), "group"])
        result["groups_passing_both_clocks"] = len(gates["event"] & gates["wall"])
        result["meets_practical_target"] = result["groups_passing_both_clocks"] == 5
        primary.append(result)
    write(processed / "primary.csv", primary)
    # Give every measured (layer, request group) one invocation in a fixed traffic mix.
    # The per-layer 5/5 gate remains in primary.csv.
    mixes = []
    for (workload, t), cells in graph.groupby(["workload", "live_t"]):
        es = cells[cells.clock == "event"]
        ws = cells[cells.clock == "wall"]
        same = latency[
            (latency.workload == workload)
            & (latency.live_t == t)
            & (latency["mode"] == "graph")
            & (latency.clock == "event")
        ]
        mixes.append(
            dict(
                workload=workload,
                tokens=t,
                depths=es.layer.nunique(),
                cases=len(es),
                stock_us=es.baseline_us.mean(),
                standalone_us=same[same.arm == "tuned_B"].median_us.mean(),
                integrated_us=same[same.arm == "tuned_D"].median_us.mean(),
                best_us=es.candidate_us.mean(),
                speedup=es.baseline_us.sum() / es.candidate_us.sum(),
                wall_speedup=ws.baseline_us.sum() / ws.candidate_us.sum(),
                saved_us=(es.baseline_us - es.candidate_us).mean(),
                eligible=cells.eligible.all(),
                depth_cells_passing=sum(
                    row["meets_practical_target"]
                    for row in primary
                    if row["workload"] == workload and row["tokens"] == t
                ),
            )
        )
    write(processed / "fixed_mix.csv", mixes)

    # Thermal/power clocks are sampled once a second rather than attributed to any single kernel.
    telemetry = []
    for path in sorted(raw.glob("*.telemetry.csv")):
        data = pd.read_csv(path, skipinitialspace=True)
        data.columns = data.columns.str.strip()
        cols = list(data.columns)
        if len(cols) != 9:
            continue
        for state, subset in data.groupby(cols[1]):
            for field in cols[2:]:
                numbers = subset[field].astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0]
                vals = pd.to_numeric(numbers, errors="coerce").dropna()
                if len(vals):
                    telemetry.append(
                        dict(
                            run=path.name.split(".")[0],
                            field=field,
                            state=state,
                            samples=len(vals),
                            minimum=vals.min(),
                            median=vals.median(),
                            maximum=vals.max(),
                        )
                    )
    if telemetry:
        write(processed / "telemetry.csv", telemetry)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", type=Path, default=ROOT / "processed")
    p.add_argument("--raw", type=Path, default=ROOT / "raw")
    args = p.parse_args()
    report_tables(args.processed, args.raw)
