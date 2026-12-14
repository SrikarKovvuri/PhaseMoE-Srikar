"""Match CUPTI examples to unprofiled rounds and stratify by the previous graph."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

from cross_hardware_validation.benchmarks.kernel.design import latency, read, write


def previous(r):
    """Track the previous graph across consecutive shuffled rounds of one case."""
    data = defaultdict(lambda: defaultdict(list))
    last = None
    for i, order in enumerate(r["timing"]["orders"]):
        for name in order:
            key = name.split("/")[0]
            if last is not None:
                data[key][last].append(r["timing"]["samples_us"][name]["event"][i])
            if key == "auto":
                last = "auto"
            else:
                last = r["launch_from_dispatch"][key]["path"]
    return data


def telemetry(root):
    for f in root.glob("telemetry_*.csv"):
        with f.open() as stream:
            for r in list(csv.reader(stream))[1:]:
                if len(r) < 7:
                    continue
                try:
                    stamp = datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f")
                    temp, power, sm, mem = (float(r[i].split()[0]) for i in (2, 3, 5, 6))
                except (ValueError, IndexError):
                    continue
                yield dict(
                    time=stamp.replace(tzinfo=timezone.utc).timestamp(),
                    temp_c=temp,
                    power_w=power,
                    sm_mhz=sm,
                    mem_mhz=mem,
                )


def summary(rows):
    arms = [k for k in ("auto", "A", "B", "C", "D", "E") if all(k in r["specs"] for r in rows)]
    return dict(
        cases=len(rows),
        medians_us={key: mean(latency(r, key) for r in rows) for key in arms},
        wall_us={key: mean(latency(r, key, "wall") for r in rows) for key in arms},
    )


def compare(root):
    rows = [r for path in sorted((root / "raw").glob("real_t2_l*.json.gz")) for r in read(path)]
    now = {r["inputs"][0]: r for r in rows}
    if len(now) != 60:
        raise ValueError("Require complete two-token confirmation")
    groups = defaultdict(list)
    for r in rows:
        groups[r["occupancy"][0]["duplicates"]].append(r)
    outcomes = {r["inputs"][0]: previous(r) for r in rows}
    by_history = {}
    for path in ("auto", "direct", "implicit", "grouped"):
        strata = {}
        for arm in ("auto", "A", "B", "C", "D", "E"):
            values = [x[arm][path] for x in outcomes.values() if x[arm][path]]
            if values:
                strata[arm] = dict(
                    event_us=mean(median(xs) for xs in values),
                    cases=len(values),
                    min_samples=min(map(len, values)),
                    max_samples=max(map(len, values)),
                )
        if strata:
            by_history[path] = strata

    def midpoint(r):
        t = r["timing"]
        return (t["round_start_epoch_s"][0] + t["finish_epoch_s"]) / 2

    start, end = min(map(midpoint, rows)), max(map(midpoint, rows))
    readings = list(telemetry(root))
    window = [x for x in readings if start <= x["time"] <= end]
    hardware = {"samples": len(window)}
    if window:
        for k in ("temp_c", "power_w", "sm_mhz", "mem_mhz"):
            vals = [x[k] for x in window]
            hardware[k] = dict(min=min(vals), median=median(vals), max=max(vals))

    examples = {}
    for path in sorted((root / "profiles").glob("real_t2_*.json.gz")):
        p = read(path)
        if "unavailable" in p:
            examples[path.name] = dict(unavailable=p["unavailable"])
            continue
        r = now[p["input"]]
        assert r["ids"][0] == p["ids"]
        scans = outcomes[p["input"]]
        examples[path.name] = dict(
            cohort=r["cohort"],
            layer=r["layer"],
            phase=r["family"],
            group=r["group"],
            shared=r["occupancy"][0]["duplicates"],
            timestamp=midpoint(r),
            nearest=min(readings, key=lambda v: abs(v["time"] - midpoint(r))) if readings else None,
            timing=summary([r]),
            profile=p["medians"],
            previous={
                arm: {
                    k: dict(median_us=median(vals), n=len(vals))
                    for k, vals in scans[arm].items()
                    if vals
                }
                for arm in p["medians"]
            },
        )
    return dict(
        all=summary(rows),
        by_shared={k: summary(v) for k, v in sorted(groups.items())},
        previous=by_history,
        telemetry=hardware,
        examples=examples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    write(args.out, compare(args.root))
