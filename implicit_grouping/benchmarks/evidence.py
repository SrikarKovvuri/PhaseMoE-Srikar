"""Compute cross-cohort policy comparisons and flag clock disagreements."""

import argparse
from pathlib import Path
from statistics import mean, median

from .reduce import ROOT, group_rows, load, split, write


def summarize(label, rows):
    for keys, cases in split(rows, ["clock"]):
        result = dict(population=label, cases=len(cases), **keys)
        for k in (
            "best_native",
            "shipped",
            "direct",
            "grouped",
            "owner",
            "builder",
            "D_parallel",
            "best_previous",
            "parallel_direct",
            "parallel_owner",
            "C_parallel",
            "static",
            "oracle",
        ):
            names = ["tuned_" + k if "tuned_" + k in r else k for r in cases]
            if all(name in r for name, r in zip(names, cases)):
                cost = mean(r[name] for name, r in zip(names, cases))
                result[k] = cost
                result["vs_" + k] = result["best_native"] / cost
                result["saved_" + k] = result["best_native"] - cost
        yield result


def report(root):
    def read(name):
        return list(group_rows(root, root / f"raw/{name}.json.gz"))

    real = [r for r in read("real") if r["family"].startswith(("templated", "varied"))]
    yield from summarize("real", real)
    yield from summarize("real_disjoint", [r for r in real if not r["duplicates"]])
    yield from summarize("real_shared", [r for r in real if r["duplicates"]])
    boundaries = [r for e in (64, 128, 256) for r in read(f"confirm_e{e}")]
    yield from summarize("three_boundaries", boundaries)
    if (root / "raw/router.json.gz").exists():
        yield from summarize("router", read("router"))
        nearby = [r for e in (64, 128, 256) for r in read(f"neighbors_e{e}")]
        yield from summarize("nine_shapes", boundaries + nearby)


def clocks(root):
    for path in sorted((root / "raw").glob("*.json.gz")):
        if not path.stem.startswith(("real.", "confirm_", "boundary.", "uniform_")):
            continue
        rows = load(path)
        for arm in rows[0]["timing"]["samples_us"]:
            gaps = []
            for row in rows:
                s = row["timing"]["samples_us"].get(arm)
                if s:
                    gaps.extend(w - e for w, e in zip(s["wall"], s["event"], strict=True))
            yield dict(
                run=path.name.split(".")[0],
                arm=arm,
                observations=len(gaps),
                wall_below_event=sum(v < 0 for v in gaps),
                median_wall_minus_event_us=median(gaps),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    base = p.parse_args().root
    for root in (base, base / "repeat", base / "boundary"):
        if root != base / "boundary":
            write(root / "policies.csv", list(report(root)))
        write(root / "clock_check.csv", list(clocks(root)))
