"""Summarize metadata-only time by shape, route-change policy and launch mode."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirmation", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    opener = gzip.open if args.confirmation.suffix == ".gz" else open
    with opener(args.confirmation, "rt") as stream:
        data = json.load(stream)
    if data["status"] != "complete":
        raise ValueError("Incomplete confirmation")
    frozen = json.loads(args.frozen.read_text())
    if data["metadata_sources"] != frozen["sources"]:
        raise ValueError("Frozen source fingerprint mismatch")
    groups = defaultdict(list)
    for r in data["rows"]:
        groups[r["tokens"]].append(r)
    summaries = []
    for t, rows in sorted(groups.items()):
        if {r["seed"] for r in rows} != {0, 11, 22} or len(rows) != 3:
            raise ValueError("Incomplete trial set")
        name = frozen["choices"][str(t)]
        for phase in ("fixed", "changing"):
            for mode in ("eager", "graph"):
                for clock in ("wall_us", "event_us", "submit_us"):
                    stats = [r["measurements"][phase][mode]["strategies"] for r in rows]
                    latencies = {key: [median(trial[key][clock]) for trial in stats]
                                 for key in ("historical", "torch_out", name)}
                    historical, allocated, candidate = latencies.values()
                    ratios = [a / b for a, b in zip(historical, candidate)]
                    out_ratios = [a / b for a, b in zip(allocated, candidate)]
                    median_lat = {key + "_us": median(v) for key, v in latencies.items()}
                    summaries.append({"tokens": t, "variant": name, "routes": phase, "execution": mode,
                                      "clock": clock, "historical_us": median_lat["historical_us"],
                                      "torch_out_us": median_lat["torch_out_us"], "fused_us": median(candidate),
                                      "historical_over_fused": median(ratios), "min_trial_ratio": min(ratios),
                                      "max_trial_ratio": max(ratios), "torch_out_over_fused": median(out_ratios),
                                      "min_out_ratio": min(out_ratios), "max_out_ratio": max(out_ratios)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    print(f"{len(groups)} shapes across {len(data['rows'])} independent input/order trials")


if __name__ == "__main__":
    main()
