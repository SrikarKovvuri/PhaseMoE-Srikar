"""Held-out frozen-winner and individual comparisons against the actual model-factory block."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyze import digest, interval, read, write_csv


def summarize(archive, freeze):
    groups = defaultdict(list)
    for row in archive["rows"]:
        if len(row["timing"]["orders"]) < 50:
            raise ValueError("Expected at least 50 held-out rounds")
        groups[row["kind"], row["t"]].append(row)
    trials, totals = [], []
    for (kind, t), rows in sorted(groups.items()):
        assert {r["group"] for r in rows} == set(range(2, 7))
        choice = freeze["choices"][str(t)]
        baseline = choice["best_native"]
        if baseline is None:
            baseline = "model_default"
        candidate = choice["candidate"]
        eligible = {
            arm: all(
                state["passed"] for r in archive["rows"] if r["t"] == t for state in r["arms"][arm]
            )
            for arm in rows[0]["arms"]
        }
        for tag in eligible:
            for mode in ("eager", "graph"):
                for clock in ("wall", "event"):
                    per = []
                    for r in rows:
                        s = r["timing"]["samples_us"]
                        a = np.array(s[baseline + "/" + mode][clock])
                        b = np.array(s[tag + "/" + mode][clock])
                        assert a.shape == b.shape and np.all(a > 0) and np.all(b > 0)
                        entry = dict(
                            kind=kind,
                            t=t,
                            group=r["group"],
                            baseline=baseline,
                            arm=tag,
                            mode=mode,
                            clock=clock,
                            baseline_us=np.median(a),
                            arm_us=np.median(b),
                            ratio=np.median(a / b),
                            saved_us=np.median(a - b),
                            eligible=eligible[tag] and eligible[baseline],
                        )
                        trials.append(entry)
                        per.append(entry)
                    ratios = [r["ratio"] for r in per]
                    lo, hi = interval(ratios)
                    totals.append(
                        dict(
                            kind=kind,
                            t=t,
                            baseline=baseline,
                            arm=tag,
                            mode=mode,
                            clock=clock,
                            preselected=bool(candidate and tag == candidate.split("/")[-1]),
                            correct=eligible[tag] and eligible[baseline],
                            baseline_us=np.median([r["baseline_us"] for r in per]),
                            arm_us=np.median([r["arm_us"] for r in per]),
                            speedup=np.median(ratios),
                            min_ratio=min(ratios),
                            max_ratio=max(ratios),
                            median_saved_us=np.median([r["saved_us"] for r in per]),
                            bootstrap95_lo=lo,
                            bootstrap95_hi=hi,
                            all_five_win=eligible[tag]
                            and eligible[baseline]
                            and min(ratios) >= 1.05,
                        )
                    )
    return trials, totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--choices", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    raw = read(a.raw)
    assert raw["status"] == "complete" and raw["model_choices_sha256"] == digest(a.choices)
    trials, totals = summarize(raw, read(a.choices))
    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(a.out / "model_trials.csv", trials)
    write_csv(a.out / "model_summary.csv", totals)
    print(f"{len(trials)} trial rows, {len(totals)} summary rows")


if __name__ == "__main__":
    main()
