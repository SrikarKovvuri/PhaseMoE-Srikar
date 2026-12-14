"""Summarize exact production-branch checks and paired overlap control timings."""

import argparse
import csv
import gzip
import importlib
import json
from pathlib import Path
from statistics import median

pair = importlib.import_module("retest_vllm.01_direct_grouped.report").pair


def report(raw, out):
    with gzip.open(raw, "rt") as f:
        d = json.load(f)
    assert d["status"] == "complete" and len(d["rows"]) == 10
    assert all(row["bitwise"] and not row["patch"]["force"] for row in d["fallback"])
    trials = []
    for r in d["rows"]:
        assert r["branch"] == dict(force=True, grouped=True)
        assert r["original"] == dict(force=False, grouped=False)
        assert len(r["checks"]) == 6 and all(c["passed"] and c["bitwise"] for c in r["checks"])
        for mode in ("graph", "eager"):
            for clock in ("event", "wall"):
                for base in ("stock", "harness_E"):
                    speed, delta, us, patch_us = pair(r["timing"], base, "branch", mode, clock)
                    trials.append(
                        dict(
                            overlap=r["overlap"],
                            seed=r["seed"],
                            mode=mode,
                            clock=clock,
                            baseline=base,
                            baseline_us=us,
                            patch_us=patch_us,
                            paired_speedup=speed,
                            paired_saving_us=delta,
                        )
                    )
    with out.open("w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=trials[0], lineterminator="\n")
        wr.writeheader()
        wr.writerows(trials)
    for overlap in (0, 8):
        for base in ("stock", "harness_E"):
            for clock in ("event", "wall"):
                rows = [
                    r
                    for r in trials
                    if (r["overlap"], r["mode"], r["clock"], r["baseline"])
                    == (overlap, "graph", clock, base)
                ]
                x = [r["paired_speedup"] for r in rows]
                print(
                    overlap,
                    base,
                    clock,
                    *(
                        round(j, 3)
                        for j in (
                            median(x),
                            min(x),
                            max(x),
                            median(r["paired_saving_us"] for r in rows),
                        )
                    ),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    report(a.raw, a.out)
