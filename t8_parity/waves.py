"""Offline post-hoc decomposition of timed, closed-loop serving rounds.

Example: python t8_parity/waves.py t8_serving/results/paired/serving.zip --out tmp/waves
"""

import argparse
import csv
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile


def decompose(sample, c):
    """Partition the client clock at each wave's last first / last final arrival."""
    requests = sample["requests"]
    if sample["concurrency"] != c or sample["metrics"]["failures"]:
        raise ValueError("Failed or unmatched sample")
    last = 0.0
    waves = []
    for offset in range(0, len(requests), c):
        req = requests[offset : offset + c]
        n = req[0]["expected"]
        if n <= 16 or any(
            t["error"] or t["expected"] != n or len(t["arrivals_ms"]) != n
            or t["finish"] != "length" or t["sent_ms"] != t["start_ms"]
            or any(a > b for a, b in pairwise(t["arrivals_ms"]))
            for t in req
        ):
            raise ValueError("Need complete fixed-length waves with client clocks")
        first = [t["start_ms"] + t["arrivals_ms"][0] for t in req]
        end = [t["start_ms"] + t["arrivals_ms"][-1] for t in req]
        if min(first) <= last or max(first) >= min(end):
            raise ValueError("Token arrivals overlap wave boundaries")
        wave = dict(width=len(req), tokens=n, opening_ms=max(first) - last,
                    streaming_ms=max(end) - max(first))
        # For n=64 the main diagnostic uses positions 8 -> 56 inclusive (48 gaps).
        for trim in (1, 4, 8, 12):
            wave[f"gap{trim}_ms"] = median(
                (t["arrivals_ms"][-trim-1] - t["arrivals_ms"][trim-1]) / (n - 2*trim)
                for t in req
            )
        waves.append(wave)
        last = max(end)
    wall = 1000 * sample["seconds"]
    return waves, dict(opening_ms=sum(w["opening_ms"] for w in waves),
                       streaming_ms=sum(w["streaming_ms"] for w in waves),
                       finish_ms=wall-last, wall_ms=wall)


def analyze(archive, candidate="X"):
    with ZipFile(archive) as z:
        rows = [json.loads(line) for line in z.read("samples.jsonl" if "samples.jsonl" in z.namelist() else "raw.jsonl").splitlines()]
    samples = {}
    for row in rows:
        if row["kind"] == "timing":
            key = row["concurrency"], row["rep"], row["arm"]
            if key in samples:
                raise ValueError("Duplicate measurement")
            samples[key] = row["sample"]
    records, wall_deltas = [], []
    groups = defaultdict(list)
    for c, rep in sorted({(c, r) for c, r, _ in samples}):
        a, x = [samples[c, rep, arm] for arm in ("A", candidate)]
        if (a["request_digest"] != x["request_digest"]
                or [t["id"] for t in a["requests"]] != [t["id"] for t in x["requests"]]):
            raise ValueError("Unpaired prompts")
        wa, ta = decompose(a, c)
        wx, tx = decompose(x, c)
        delta = {k: ta[k]-tx[k] for k in ta}
        if abs(sum(delta[k] for k in ("opening_ms","streaming_ms","finish_ms"))-delta["wall_ms"]) > 1e-6:
            raise ValueError("Inconsistent wall times")
        wall_deltas.append(dict(c=c, rep=rep, **delta))
        for wave, (left, right) in enumerate(zip(wa, wx, strict=True), 1):
            if (left["width"], left["tokens"]) != (right["width"], right["tokens"]):
                raise ValueError("Unpaired wave")
            record = dict(c=c, wave=wave, width=left["width"], rep=rep, tokens=left["tokens"])
            for k in left:
                if k.endswith("_ms"):
                    record["A_"+k], record[candidate+"_"+k] = left[k], right[k]
                if k.startswith("gap"):
                    record[k[:-3]+"_ratio"] = left[k] / right[k]
            records.append(record)
            groups[c, wave, left["width"]].append(record)
    stats = []
    for (c, wave, width), repetitions in sorted(groups.items()):
        paired = [r["gap8_ratio"] for r in repetitions]
        result = dict(c=c, wave=wave, width=width, trials=len(paired),
                      A_gap_ms=median(r["A_gap8_ms"] for r in repetitions),
                      candidate_gap_ms=median(r[candidate+"_gap8_ms"] for r in repetitions),
                      paired=median(paired), minimum=min(paired), maximum=max(paired))
        for trim in (1, 4, 12):
            result[f"trim{trim}_paired"] = median(r[f"gap{trim}_ratio"] for r in repetitions)
        stats.append(result)
    return records, stats, wall_deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--candidate", choices=("X","Y"), default="X")
    args = parser.parse_args()
    rows, stats, deltas = analyze(args.archive, args.candidate)
    for r in stats:
        print("C{c} wave {wave} ({width} requests): {A_gap_ms:.4f} -> {candidate_gap_ms:.4f} ms, "
              "{paired:.4f}x [{minimum:.4f}, {maximum:.4f}]".format(**r))
    for c in sorted({r["c"] for r in deltas}):
        group = [r for r in deltas if r["c"] == c]
        print("Mean stock minus candidate ms, C" + str(c),
              {k: round(mean(r[k] for r in group), 3) for k in group[0] if k.endswith("_ms")})
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        for name, table in [("waves", rows), ("wave_stats", stats), ("wall_deltas", deltas)]:
            with (args.out / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)


if __name__ == "__main__":
    main()

