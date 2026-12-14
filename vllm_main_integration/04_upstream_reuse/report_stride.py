"""Reduce paired comparisons of the unmerged CUDA stride change."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def paired(samples, a, b, mode, clock):
    x = samples[a + "/" + mode][clock]
    y = samples[b + "/" + mode][clock]
    return dict(
        base_us=median(x),
        candidate_us=median(y),
        ratio=median([s / v for s, v in zip(x, y)]),
        saved_us=median([s - v for s, v in zip(x, y)]),
    )


def collect(data):
    rows = []
    for section in ("stages", "rows"):
        for rec in data[section]:
            s = rec["timing"]["samples_us"]
            contrasts = (
                [
                    ("original", "pr"),
                    ("stock", "pr"),
                    ("historical", "pr"),
                    ("production_candidate", "pr"),
                ]
                if section == "stages"
                else [
                    ("original", "pr"),
                    ("grouped", "pr"),
                    ("old_builder", "pr"),
                    ("stock_shipped", "pr"),
                    ("stock_tuned", "pr"),
                    ("best_native", "pr"),
                ]
            )
            for mode in ("graph", "eager"):
                for clock in ("event", "wall"):
                    for name, b in contrasts:
                        a = name
                        if name == "best_native":
                            a = min(
                                ("stock_shipped", "stock_tuned"),
                                key=lambda k: paired(s, k, b, mode, clock)["ratio"],
                            )
                        if a + "/" + mode not in s:
                            continue
                        rows.append(
                            dict(
                                scope="stage" if section == "stages" else "block",
                                t=rec["t"],
                                phase=rec.get("phase", "synthetic"),
                                layer=rec.get("layer", ""),
                                group=rec.get("group", rec.get("seed")),
                                mode=mode,
                                clock=clock,
                                baseline=name,
                                actual_baseline=a,
                                **paired(s, a, b, mode, clock),
                            )
                        )
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(raw, out):
    with gzip.open(raw, "rt") as f:
        d = json.load(f)
    assert d["status"] == "complete"
    rows = collect(d)
    write_csv(out / "pr_trials.csv", rows)
    groups = defaultdict(list)
    for r in rows:
        groups[
            tuple(r[k] for k in ("scope", "t", "phase", "layer", "mode", "clock", "baseline"))
        ].append(r)
    summaries = []
    for keys, group in groups.items():
        vals = [r["ratio"] for r in group]
        summaries.append(
            dict(
                zip(("scope", "t", "phase", "layer", "mode", "clock", "baseline"), keys),
                ratio=median(vals),
                low=min(vals),
                high=max(vals),
                saved_us=median([r["saved_us"] for r in group]),
                practical_each=len(group) == 5 and min(vals) >= 1.05,
            )
        )
    write_csv(out / "pr_summary.csv", summaries)
    totals = defaultdict(list)
    for row in rows:
        if row["scope"] == "block":
            totals[tuple(row[k] for k in ("t", "mode", "clock", "baseline"))].append(row)
    if totals:
        full = []
        for key, group in totals.items():
            original = sum(row["base_us"] for row in group) / len(group)
            candidate = sum(row["candidate_us"] for row in group) / len(group)
            full.append(dict(zip(("t", "mode", "clock", "baseline"), key),
                             cases=len(group), base_us=original, candidate_us=candidate,
                             ratio=original / candidate, saved_us=original - candidate))
        write_csv(out / "pr_block_totals.csv", full)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.raw, a.out)
