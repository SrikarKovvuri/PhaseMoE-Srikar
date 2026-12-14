"""Reduce randomized paired measurements without selecting a candidate on confirmation data."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    with gzip.open(path, "rt") as f:
        result = json.load(f)
    if result["status"] != "complete":
        raise ValueError(f"Incomplete archive: {path}")
    return result


def write(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def typical_interval(values):
    """Interval for the median over independent groups; retain the observed range separately."""
    v = np.asarray(values)
    if len(v) < 2:
        return None, None
    rng = np.random.default_rng(713)
    return np.quantile(np.median(rng.choice(v, size=(2000, len(v))), axis=1), [0.025, 0.975])


def reduce(archives, frozen, out):
    out.mkdir(exist_ok=True, parents=True)
    pairs, budgets, latencies = [], [], []
    census = []
    for archive in archives:
        data = read(archive)
        for row in data.get("route_census", []):
            o = row["occupancy"]
            census.append(
                dict(
                    cohort=archive.name.split(".")[0],
                    layer=row["layer"],
                    group=row["group"],
                    step=row["step"],
                    live_t=row["live_t"],
                    active=o["active"],
                    singletons=o["singletons"],
                    useful_tiles=o["tiles"],
                    padding=o["pad_fraction"],
                    mean_pair_overlap=np.mean(o["pair_overlap"]),
                    per_expert_counts=json.dumps(o["loads"]),
                )
            )
        for row in data["rows"]:
            t, actual = row["live_t"], row["executed_t"]
            source = dict(
                workload=row["kind"],
                layer=row["layer"],
                group=row["group"],
                step=row["step"],
                live_t=t,
                executed_t=actual,
                active=row["occupancy"]["active"],
                singletons=row["occupancy"]["singletons"],
                tiles=row["occupancy"]["tiles"],
                padding=row["occupancy"]["pad_fraction"],
            )
            sample = row["timing"]["samples_us"]
            checks = row["checks"]
            for mode in ("graph", "eager"):
                for clock in ("event", "wall"):
                    v = {
                        k.rsplit("/", 1)[0]: np.asarray(a[clock])
                        for k, a in sample.items()
                        if k.endswith("/" + mode)
                    }

                    def ok(k):
                        return all(
                            x["passed"]
                            # DeepEP's legal within-expert permutation passed the independent
                            # assignment oracle and produced bitwise identical expert outputs.
                            and (k.removeprefix("tuned_") == "F" or x.get("exact_live_rows", True))
                            and all(
                                x.get(field, True)
                                for field in (
                                    "exact_live_owners",
                                    "exact_padded",
                                )
                            )
                            for x in checks[k]
                        )

                    for arm, arr in v.items():
                        latencies.append(
                            dict(
                                **source,
                                mode=mode,
                                clock=clock,
                                arm=arm,
                                median_us=np.median(arr),
                                p95_us=np.quantile(arr, 0.95),
                                minimum_us=np.min(arr),
                                rounds=len(arr),
                                eligible=ok(arm),
                                capture_and_warmup_s=row["first_call_and_capture_s"][arm],
                            )
                        )
                    contrasts = [
                        (x, y, x + "/" + y)
                        for x, y in (
                            ("A", "B"),
                            ("E", "B"),
                            ("B", "C"),
                            ("C", "D"),
                            ("C_parallel", "D_parallel"),
                            ("A", "E"),
                            ("E", "F"),
                            ("B", "F"),
                            ("custom_native", "C"),
                            ("custom_direct", "D"),
                            ("A", "G_native"),
                            ("E", "G"),
                            ("B", "G"),
                            ("policy_group", "policy"),
                            ("policy_direct", "policy"),
                            ("E", "policy"),
                            ("A", "free_schedule"),
                            ("A", "free_select"),
                            ("A", "free_all"),
                            ("A", "passthrough"),
                        )
                        if x in v and y in v
                    ]
                    selection = frozen.get(str(actual), {})
                    plans = {
                        "strongest/frozen": "tuned_" + selection.get("winner", ""),
                        "strongest/native_router": "tuned_"
                        + selection.get("native_router_winner", ""),
                    }
                    plans.update(
                        ("strongest/" + arm, arm)
                        for arm in v
                        if arm.startswith("tuned_") or arm in ("G_native", "B", "D", "E")
                    )
                    for label, candidate in plans.items():
                        if candidate in v:
                            base = min(
                                (k for k in ("A", "A_shipped", "tuned_A") if k in v and ok(k)),
                                key=lambda k: np.median(v[k] / v[candidate]),
                            )
                            contrasts.append((base, candidate, label))
                    for a, b, contrast in contrasts:
                        x, y = v[a], v[b]
                        pairs.append(
                            dict(
                                **source,
                                mode=mode,
                                clock=clock,
                                contrast=contrast,
                                base=a,
                                candidate=b,
                                eligible=ok(a) and ok(b),
                                baseline_us=np.median(x),
                                candidate_us=np.median(y),
                                speedup=np.median(x / y),
                                saved_us=np.median(x - y),
                                first_half_speedup=np.median((x / y)[: len(x) // 2]),
                                second_half_speedup=np.median((x / y)[len(x) // 2 :]),
                            )
                        )
                    for stage in ("free_schedule", "free_select", "free_all"):
                        if stage not in v:
                            continue
                        for target in (1.02, 1.05, 1.10):
                            budgets.append(
                                dict(
                                    **source,
                                    mode=mode,
                                    clock=clock,
                                    stage=stage,
                                    target=target,
                                    required_us=np.median(v["A"] * (1 - 1 / target)),
                                    free_saved_us=np.median(v["A"] - v[stage]),
                                    implementation_budget_us=np.median(v["A"] / target - v[stage]),
                                )
                            )
    groups = defaultdict(list)
    for r in pairs:
        groups[
            tuple(
                r[k]
                for k in ("workload", "layer", "live_t", "executed_t", "mode", "clock", "contrast")
            )
        ].append(r)
    summary = []
    for key, g in groups.items():
        speed = [r["speedup"] for r in g]
        eligible = all(r["eligible"] for r in g)
        lo, hi = typical_interval(speed)
        summary.append(
            dict(
                zip(
                    ("workload", "layer", "live_t", "executed_t", "mode", "clock", "contrast"), key
                ),
                groups=len(g),
                eligible=eligible,
                median_speedup=np.median(speed),
                min_speedup=min(speed),
                max_speedup=max(speed),
                median_saved_us=np.median([r["saved_us"] for r in g]),
                bootstrap_lo=lo,
                bootstrap_hi=hi,
                pass_every_group=eligible
                and {r["group"] for r in g} == set(range(2, 7))
                and min(speed) >= 1.05,
            )
        )
    write(out / "latencies.csv", latencies)
    write(out / "paired.csv", pairs)
    write(out / "groups.csv", summary)
    write(out / "budgets.csv", budgets)
    if census:
        write(out / "decode_route_census.csv", census)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "raw")
    p.add_argument("--out", type=Path, default=ROOT / "processed")
    a = p.parse_args()
    reduce(
        [a.raw / (f + ".json.gz") for f in ("confirm", "shapes", "external")],
        json.loads((a.raw / "selected.json").read_text()),
        a.out,
    )
