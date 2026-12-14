"""Paired contrasts from confirmation archives. Resample held-out groups, never graph rounds."""

import argparse
import itertools
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import quantiles

from .design import read
from .reduce import cases, labels, save

# Include same-tile interventions to separate dispatch, builder, reader and schedule fusion.
CONTRASTS = [
    *(("production", arm) for arm in "ABCDE"),
    *(("A", arm) for arm in ("B", "C", "D", "E", "Bm", "Cm", "Dm", "Em")),
    ("Bm", "Cm"),
    ("Bm", "Dm"),
    ("Cm", "Dm"),
    ("Cm", "separate"),
    ("separate", "Em"),
    ("B", "C"),
    ("B", "D"),
    ("C", "D"),
    ("C", "E"),
]


@lru_cache(maxsize=8)
def resamples(n):
    if n <= 5:
        return tuple(itertools.product(range(n), repeat=n))
    rng = random.Random(12391)
    return tuple(tuple(rng.choices(range(n), k=n)) for _ in range(2000))


def interval(groups):
    """Compute the ratio of summed case medians, honoring unequal cluster sizes."""
    base, alt = zip(*groups, strict=True)
    observed = [a / b for a, b in groups]
    if len(groups) >= 3:
        draws = [
            sum(base[i] for i in idx) / sum(alt[i] for i in idx) for idx in resamples(len(groups))
        ]
        bounds = quantiles(draws, n=40, method="inclusive")
        low, high = bounds[0], bounds[-1]
    else:
        low, high = None, None
    return dict(
        groups=len(groups),
        speedup=sum(base) / sum(alt),
        low=low,
        high=high,
        min_group=min(observed),
        max_group=max(observed),
    )


def contrasts(root):
    results = defaultdict(list)
    for prefix in ("real_t", "overlap", "e"):
        for path in sorted((root / "raw").glob(prefix + "*.json.gz")):
            for row in read(path):
                clocks = defaultdict(dict)
                for r in cases(row):
                    clocks[r["clock"]][r["arm"]] = r
                for clock, arms in clocks.items():
                    prod = arms["A"]["production"]
                    for ref, key in CONTRASTS:
                        control = prod if ref == "production" else ref
                        if control not in arms or key not in arms:
                            continue
                        a, b = arms[control], arms[key]
                        pair = (row["group"], a["latency_us"], b["latency_us"])
                        for label in labels(row):
                            results[label, clock, ref, key].append(
                                pair if a["correct"] and b["correct"] else None
                            )

    records = []
    for (label, clock, ref, arm), pairs in sorted(results.items()):
        # Do not drop a failing case and report a surviving subset.
        if None in pairs:
            continue
        totals = defaultdict(lambda: [0.0, 0.0])
        for group, a, b in pairs:
            totals[group][0] += a
            totals[group][1] += b
        records.append(
            dict(
                workload=label,
                clock=clock,
                baseline=ref,
                arm=arm,
                cases=len(pairs),
                saved_us=sum(a - b for _, a, b in pairs) / len(pairs),
                **interval([totals[k] for k in sorted(totals)]),
            )
        )
    save(root / "intervals.csv", records)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    contrasts(p.parse_args().root)
