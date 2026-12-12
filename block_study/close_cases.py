"""Predeclared follow-up: repeat the closest meaningful-speedup decisions in each size regime."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def select(rows):
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["t"], row["kind"]].append(row)
    selected = set()
    for prefix in ("", "graph_"):
        for low, high in ((1, 4), (5, 32), (33, 256), (257, 2048)):
            candidates = []
            for (t, kind), trials in by_case.items():
                if not low <= t <= high:
                    continue
                ratios = []
                for trial in trials:
                    samples = trial["timing"]["samples_us"]
                    b, policy = (median(samples[prefix + k]["wall"]) for k in ("B", "P"))
                    ratios.append(b / policy)
                candidates.append((abs(median(ratios) - 1.05), t, kind))
            if candidates:
                _, t, kind = min(candidates)
                selected.add((t, kind))
    return sorted(selected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with gzip.open(args.primary, "rt") as f:
        data = json.load(f)
    if data["status"] != "complete":
        raise ValueError("Incomplete primary run")
    with args.output.open("x") as f:
        json.dump(select(data["rows"]), f, indent=2)
        f.write("\n")
