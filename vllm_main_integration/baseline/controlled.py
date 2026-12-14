"""Reduce every measured controlled routing matrix without fitting a new candidate."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median


def reduce(source, output):
    with gzip.open(source, "rt") as f:
        raw = json.load(f)
    assert raw["status"] == "complete"
    table = []
    total = errors = 0
    for case in raw["rows"]:
        occ = case["occupancy"]
        for name, check in case["checks"].items():
            total += 1
            errors += not check["passed"]
            row = dict(
                t=case["live_t"],
                seed=case["group"],
                family=case["kind"],
                case=case["case"],
                level=case["level"],
                active=occ["active"],
                singletons=occ["singletons"],
                useful_tiles=occ["tiles"],
                arm=name,
                passed=check["passed"],
                timed=case["timed_anchor"],
            )
            if case["timed_anchor"]:
                s = case["timing"]["samples_us"]
                for mode in ("eager", "graph"):
                    for metric in ("wall", "event"):
                        base = s[f"A/{mode}"][metric]
                        candidate = s[f"{name}/{mode}"][metric]
                        assert len(base) == len(candidate) == raw["rounds"]
                        row[f"{mode}_{metric}_us"] = median(candidate)
                        row[f"{mode}_{metric}_stock_over_arm"] = median(
                            a / b for a, b in zip(base, candidate)
                        )
                        row[f"{mode}_{metric}_saved_us"] = median(
                            a - b for a, b in zip(base, candidate)
                        )
            table.append(row)
    columns = list(dict.fromkeys(k for row in table for k in row))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)
    print(
        f"{len(raw['rows'])} matrices, {sum(r['timed_anchor'] for r in raw['rows'])} timed, "
        f"{total - errors}/{total} passed."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    reduce(a.archive, a.output)
