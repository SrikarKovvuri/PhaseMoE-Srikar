"""Compare the reported scores under identical conditioned continuations.

Usage: python fixed_stats.py serve.zip t8_serving/results/paired/serving.zip
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def extract(sample, reference):
    tokens = [r["tokens"] for r in reference["requests"]]
    if (sample["request_digest"] != reference["request_digest"]
            or sample["reference_digest"] != digest(tokens)
            or sample["metrics"]["failures"] or not sample["scores"]):
        raise ValueError("Unmatched replay")
    out, gaps = [], []
    for req, ref in zip(sample["requests"], reference["requests"], strict=True):
        if (req["id"] != ref["id"] or req["tokens"] != ref["tokens"]
                or req["error"] or req["finish"] != "length"):
            raise ValueError("Wrong continuation")
        times = req["arrivals_ms"]
        if len(times) != len(req["tokens"]) or len(times) <= 16:
            raise ValueError("Missing arrivals")
        gaps.append((times[-9] - times[7])/(len(times)-16))
        for token, scores in zip(req["tokens"], req["logprobs"], strict=True):
            if str(token) not in scores or not all(math.isfinite(x) for x in scores.values()):
                raise ValueError("Missing or nonfinite score")
            peak = max(scores.values())
            # Allow equal highest scores. The dictionary is not a tie-break oracle.
            top = frozenset(t for t, x in scores.items() if x == peak)
            out.append((-scores[str(token)], top))
    return out, median(gaps)


def compare(a, b):
    pairs = list(zip(a, b, strict=True))
    deltas = [y[0] - x[0] for x, y in pairs]
    return dict(tokens=len(pairs), A_nll=mean(x[0] for x in a), candidate_nll=mean(x[0] for x in b),
                delta_nats=mean(deltas), mean_abs_nats=mean(map(abs, deltas)),
                max_abs_nats=max(map(abs, deltas)),
                disjoint_argmax=sum(x[1].isdisjoint(y[1]) for x, y in pairs),
                either_tied=sum(len(x[1]) > 1 or len(y[1]) > 1 for x, y in pairs))


def analyze(path, prior, arms=None):
    with ZipFile(prior) as z:
        calls = [json.loads(line) for line in z.read("samples.jsonl").splitlines()]
    reference, = [r["sample"] for r in calls
                  if (r["kind"], r["arm"], r.get("rep")) == ("quality", "A", 0)]
    with ZipFile(path) as z:
        rows = [json.loads(line) for line in z.read("raw.jsonl").splitlines()]
    runs = {}
    for row in rows:
        if row["kind"] == "fixed" and row["rep"] != 0 and (arms is None or row["arm"] in arms):
            key = row["arm"], row["rep"]
            if key in runs:
                raise ValueError("Duplicate fixed run")
            runs[key] = extract(row["sample"], reference)
    for arm in sorted({a for a, _ in runs} - {"A"}):
        reps = sorted(i for a, i in runs if a == arm)
        if reps != [1, 2, 3, 4, 5] or any(("A", i) not in runs for i in reps):
            raise ValueError("Incomplete paired run")
        paired = []
        for i in reps:
            a, agap = runs["A", i]
            b, bgap = runs[arm, i]
            paired.append(dict(rep=i, A_gap_ms=agap, candidate_gap_ms=bgap, ratio=agap/bgap,
                               **compare(a, b)))
        stable = {name: all(runs[name, i][0] == runs[name, 1][0] for i in reps)
                  for name in ("A", arm)}
        yield dict(arm=arm, forced_logprobs_and_argmax_repeat_exactly=stable,
                   gap_ratio=median(r["ratio"] for r in paired), paired=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(analyze(args.archive, args.prior)), indent=2))

