"""Match identical primary and repeat groups; join low-rate telemetry only at round granularity."""

import argparse
import bisect
import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo


def read_raw(directory, name):
    with gzip.open(directory / f"{name}.json.gz", "rt") as f:
        obj = json.load(f)
    assert obj["status"] == "complete"
    return obj["rows"]


def rounds(row, arm, metric):
    return row["timing"]["samples_us"][arm + "/graph"][metric]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(raw, out, tz):
    originals = {
        (r["live_t"], r["group"]): r
        for r in read_raw(raw, "confirm")
        if r["kind"] == "decode" and r["layer"] == 0
    }
    telemetry = []
    with (raw / "clock.json.telemetry.csv").open(newline="") as f:
        for r in csv.DictReader(f, skipinitialspace=True):
            epoch = (
                datetime.strptime(r["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=ZoneInfo(tz))
                .timestamp()
            )
            telemetry.append((epoch, int(r["clocks.current.sm [MHz]"].split()[0])))
    stamps = [t[0] for t in telemetry]
    comparisons = []
    buckets = defaultdict(list)
    for repeated in read_raw(raw, "clock"):
        t, group = repeated["live_t"], repeated["group"]
        orig = originals[t, group]
        assert (orig["x_sha"], orig["timing"]["orders"]) == (
            repeated["x_sha"],
            repeated["timing"]["orders"],
        )
        event_times = repeated["timing"]["round_start_epoch_s"]
        bins = []
        for stamp in event_times:
            i = bisect.bisect_left(stamps, stamp)
            nearest = min(
                (j for j in (i - 1, i) if 0 <= j < len(telemetry)),
                key=lambda j: abs(stamp - stamps[j]),
            )
            if abs(stamp - stamps[nearest]) > 2:
                bins.append("unmatched")
            else:
                mhz = telemetry[nearest][1]
                bins.append("<1000" if mhz < 1000 else ("1000-1599" if mhz < 1600 else ">=1600"))
        for arm in ("A_shipped", "tuned_A", "B", "tuned_B", "G_native", "tuned_D_parallel"):
            for metric in ("event", "wall"):
                ref, cur = rounds(orig, arm, metric), rounds(repeated, arm, metric)
                prior_ratio = [b / c for b, c in zip(rounds(orig, "tuned_A", metric), ref)]
                new_ratio = [b / c for b, c in zip(rounds(repeated, "tuned_A", metric), cur)]
                comparisons.append(
                    dict(
                        t=t,
                        group=group,
                        arm=arm,
                        graph_clock=metric,
                        primary_us=median(ref),
                        repeat_us=median(cur),
                        repeat_over_primary_latency=median(cur) / median(ref),
                        primary_tuned_native_over_arm=median(prior_ratio),
                        repeat_tuned_native_over_arm=median(new_ratio),
                    )
                )
                for bucket, lat, ratio in zip(bins, cur, new_ratio):
                    buckets[t, group, arm, metric, bucket].append((lat, ratio))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "clock_repeat.csv", comparisons)
    write_csv(
        out / "clock_strata.csv",
        [
            dict(
                t=t,
                group=group,
                arm=arm,
                graph_clock=metric,
                nearest_sm_mhz_bin=bucket,
                rounds=len(vals),
                median_us=median(v[0] for v in vals),
                tuned_native_over_arm=median(v[1] for v in vals),
            )
            for (t, group, arm, metric, bucket), vals in buckets.items()
        ],
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=root / "raw")
    parser.add_argument("--out", type=Path, default=root / "processed")
    parser.add_argument("--timezone", default="America/New_York")
    a = parser.parse_args()
    analyze(a.raw, a.out, a.timezone)
