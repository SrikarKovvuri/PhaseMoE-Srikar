"""How much can a free per-case choice add over the best static rule on the same traffic mix?"""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def compute(files):
    cells = defaultdict(list)
    for path in files:
        with gzip.open(path, "rt") as f:
            raw = json.load(f)
        assert raw["status"] == "complete"
        for row in raw["rows"]:
            if row["live_t"] != 2:
                continue
            for mode in ("graph", "eager"):
                for clock in ("event", "wall"):
                    s = row["timing"]["samples_us"]
                    for pair in (("A", "E"), ("A", "B"), ("policy_direct", "policy_group")):
                        if not all(k + "/" + mode in s for k in pair):
                            continue
                        times = [median(s[k + "/" + mode][clock]) for k in pair]
                        paid = s.get("policy/" + mode)
                        times.append(median(paid[clock]) if paid is not None else None)
                        case = row["kind"]
                        if case.startswith("synthetic"):
                            case += "/balanced-overlap-levels"
                        cells[(case, mode, clock, *pair)].append(times)
    out = []
    for (case, mode, clock, direct, grouped), times in cells.items():
        direct_times, grouped_times, policy_times = zip(*times)
        left, right = sum(direct_times), sum(grouped_times)
        policy = sum(policy_times) if None not in policy_times else None
        oracle = sum(min(a, b) for a, b, _ in times)
        fixed = min(left, right)
        out.append(
            dict(
                workload=case,
                mode=mode,
                clock=clock,
                cases=len(times),
                direct=direct,
                grouped=grouped,
                best_fixed=direct if left < right else grouped,
                fixed_total_us=fixed,
                oracle_total_us=oracle,
                paid_total_us=policy,
                free_choice_speedup=fixed / oracle,
                paid_choice_speedup=fixed / policy if policy else None,
                oracle_budget_us_per_call=(fixed - oracle) / len(times),
            )
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "results/raw")
    p.add_argument("--out", type=Path, default=ROOT / "results/processed/decision.csv")
    a = p.parse_args()
    rows = compute([a.raw / (name + ".json.gz") for name in ("confirm", "overlap", "external")])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
