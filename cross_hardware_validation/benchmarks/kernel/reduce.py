"""Regenerate case-level and paired-group summaries without any GPU dependencies."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .design import latency, read, samples, valid


def labels(r):
    if r["split"] == "overlap":
        return [r["family"]]
    if r["split"] == "synthetic":
        return [f"e{r['experts']}_t{r['tokens']}_{r['family']}"]
    head = f"real_t{r['tokens']}"
    conditions = (
        "shared" if r["occupancy"][0]["duplicates"] else "disjoint",
        r["cohort"],
        r["family"],
        f"layer{r['layer']}",
        f"{r['cohort']}_{r['family']}",
        f"{r['cohort']}_{r['family']}_l{r['layer']}",
    )
    return [head] + [head + "_" + s for s in conditions]


def cases(row):
    for clock in ("event", "wall"):

        def get(k):
            return latency(row, k, clock)

        clean = [k for k in ("A", "shipped") if valid(row, k)]
        best = min(clean, key=get)
        prod = "auto" if row["controlled"] else best
        for key in row["specs"]:
            ok = valid(row, key)
            prod_ok = valid(row, prod)
            us = samples(row, key, clock)

            def ratio(k):
                return median(x / y for x, y in zip(samples(row, k, clock), us, strict=True))

            occ = row["occupancy"][0]
            yield dict(
                arm=key,
                clock=clock,
                correct=ok,
                production_correct=prod_ok,
                split=row["split"],
                cohort=row["cohort"],
                phase=row["family"],
                layer=row["layer"],
                group=row["group"],
                tokens=row["tokens"],
                experts=row["experts"],
                shared=occ["duplicates"],
                active=occ["active"],
                rounds=len(us),
                baseline=best,
                production=prod,
                latency_us=get(key),
                baseline_us=get(best),
                production_us=get(prod),
                paired_speedup=ratio(best) if ok else None,
                paired_production_speedup=ratio(prod) if ok and prod_ok else None,
                dispatch=row["path"]["path"],
            )


def save(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reduce(root):
    rows = []
    for prefix in ("real_t", "overlap", "e"):
        for path in sorted((root / "raw").glob(prefix + "*.json.gz")):
            rows.extend(read(path))
    groups = defaultdict(list)
    details = []
    for row in rows:
        for case in cases(row):
            details.append(case)
            for label in labels(row):
                groups[label, case["arm"], case["clock"]].append(case)
    save(root / "cases.csv", details)
    summary = []
    for (label, arm, clock), items in groups.items():
        event = groups[label, arm, "event"]
        wall = groups[label, arm, "wall"]
        passes = sum(
            e["correct"]
            and w["correct"]
            and e["production_correct"]
            and w["production_correct"]
            and min(e["paired_production_speedup"], w["paired_production_speedup"]) >= 1.05
            for e, w in zip(event, wall, strict=True)
        )
        us = mean(x["latency_us"] for x in items)
        base = mean(x["baseline_us"] for x in items)
        prod = mean(x["production_us"] for x in items)
        correct = all(x["correct"] for x in items)
        prod_ok = all(x["production_correct"] for x in items)
        summary.append(
            dict(
                workload=label,
                arm=arm,
                clock=clock,
                cases=len(items),
                correct=correct,
                production_correct=prod_ok,
                latency_us=us if correct else None,
                baseline_us=base,
                production_us=prod if prod_ok else None,
                speedup=base / us if correct else None,
                saved_us=base - us if correct else None,
                production_speedup=prod / us if correct and prod_ok else None,
                production_saved_us=prod - us if correct and prod_ok else None,
                passed_groups=passes,
                strong=passes == len(items) == 5
                and len({x["group"] for x in items}) == 5
                and min(x["rounds"] for x in items) >= 50,
            )
        )
    save(root / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    reduce(p.parse_args().root)
