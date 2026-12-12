"""Host-only dispatcher and offline fit. Frozen rules depend solely on the token count."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def choose(tokens, rule):
    if tokens <= rule["direct_through"]:
        return "D"
    if tokens <= rule["fused_through"]:
        return "F"
    return "B"


def fit(rows, prefix):
    sizes = sorted({row["t"] for row in rows})
    direct = sorted({row["t"] for row in rows if prefix + "D" in row["timing"]["samples_us"]})
    ratios = []
    threshold_evidence = defaultdict(list)
    for row in rows:
        samples = row["timing"]["samples_us"]
        times = {
            k: median(samples[prefix + k]["wall"]) for k in ("B", "F", "D") if prefix + k in samples
        }
        ratios.append((row["t"], {k: us / times["B"] for k, us in times.items()}))
        for k, us in times.items():
            threshold_evidence[(row["t"], row["kind"], k)].append(times["B"] / us)

    candidates = []
    for d in [0, *direct]:
        for f in [d, *(t for t in sizes if t > d)]:
            rule = {"direct_through": d, "fused_through": f}
            choices = {choose(t, rule) for t in sizes}
            score = mean(r[choose(t, rule)] for t, r in ratios)
            candidates.append((score, len(choices), d, f, rule))
    candidates.sort(key=lambda c: c[:4])
    score, _, _, _, rule = candidates[0]
    eligible = [
        dict(t=t, kind=kind, strategy=k, trial_speedups=vals)
        for (t, kind, k), vals in sorted(threshold_evidence.items())
        if k != "B" and len(vals) >= 3 and min(vals) >= 1.05
    ]
    if not eligible:
        rule = {"direct_through": 0, "fused_through": 0}
        score = 1.0
    return dict(
        rule=rule,
        score=score,
        eligible=eligible,
        candidates=len(candidates),
        fixed_B_score=1.0,
        fixed_F_score=mean(r["F"] for _, r in ratios),
        fixed_D_score_common=mean(r["D"] for _, r in ratios if "D" in r),
        training_rows=len(rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.training, "rt") as f:
        run = json.load(f)
    if run["kind"] != "full-block train" or run["status"] != "complete":
        raise ValueError("Policy fitting requires a completed training run")
    rows = run["rows"]
    result = {
        "training_sha256": hashlib.sha256(args.training.read_bytes()).hexdigest(),
        "objective": "Mean wall latency normalized to tuned B, with equal case/seed weights",
        "seeds": sorted({r["seed"] for r in rows}),
        "eager": fit(rows, ""),
        "graph": fit(rows, "graph_"),
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    for mode in ("eager", "graph"):
        print(mode, result[mode]["rule"], result[mode]["score"])


if __name__ == "__main__":
    main()
