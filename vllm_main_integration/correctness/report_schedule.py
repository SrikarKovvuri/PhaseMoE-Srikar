"""Summarize paired operator measurements at fixed token counts."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median


def rows(report):
    out = []
    for record in report["rows"]:
        t, seed = record["tokens"], record["seed"]
        samples = record["timing"]["samples_us"]
        for mode in ("graph", "eager"):
            for clock in ("event", "wall"):
                stock = samples[f"native/{mode}"][clock]
                for method in ("branch", "historical"):
                    if f"{method}/{mode}" not in samples:
                        continue
                    variant = samples[f"{method}/{mode}"][clock]
                    ratios = [s / v for s, v in zip(stock, variant)]
                    deltas = [s - v for s, v in zip(stock, variant)]
                    assert len(ratios) == 50
                    out.append(
                        dict(
                            tokens=t,
                            seed=seed,
                            mode=mode,
                            clock=clock,
                            method=method,
                            native_us=median(stock),
                            candidate_us=median(variant),
                            speedup=median(ratios),
                            saved_us=median(deltas),
                        )
                    )
    return out


def main(raw, out):
    with gzip.open(raw, "rt") as f:
        data = json.load(f)
    assert data["status"] == "complete"
    records = rows(data)
    with out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.raw, a.out)
