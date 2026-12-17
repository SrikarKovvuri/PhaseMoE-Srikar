"""Inspect only the shared prefix of every request in the prequeued controls.

The logprob controls and live scheduling experiments are separate. This diagnostic
is exploratory and has no independent deployments or guarantee of equal routes.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


def analyze(archive):
    with ZipFile(archive) as z:
        raw = [json.loads(line) for line in z.read("samples.jsonl").splitlines()]
    controls = {}
    for row in raw:
        if row["kind"] == "quality":
            key = row["arm"], row["rep"]
            if key in controls:
                raise ValueError("Duplicate control")
            controls[key] = row["sample"]
    ref = controls["A", 0]
    shared = min(r["expected"] for r in ref["requests"])
    for sample in controls.values():
        if (sample["request_digest"] != ref["request_digest"]
                or len(sample["requests"]) != sample["concurrency"]
                or sample["metrics"]["failures"]):
            raise ValueError("Mismatched controls")
        for t, base in zip(sample["requests"], ref["requests"], strict=True):
            n = t["expected"]
            if (t["id"] != base["id"] or t["error"] or t["start_ms"] != 0
                    or len(t["arrivals_ms"]) != n or t["chunks"] != [1]*n
                    or len(t["tokens"]) != n or len(t["logprobs"]) != n):
                raise ValueError("Need complete, synchronized single-token streams")
            for i, (a, b) in enumerate(zip(base["tokens"], t["tokens"], strict=True)):
                if a != b:
                    shared = min(i, shared)
                    break
    if shared < 2:
        raise ValueError("No common output interval")
    for rep in sorted({r for _, r in controls}):
        def gap(arm):
            return median(
                (t["arrivals_ms"][shared - 1] - t["arrivals_ms"][0]) / (shared - 1)
                for t in controls[arm, rep]["requests"]
            )
        stock, stripe = gap("A"), gap("X")
        yield dict(rep=rep, width=ref["concurrency"], common_tokens=shared,
                   A_ms=stock, X_ms=stripe, ratio=stock/stripe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = list(analyze(args.archive))
    for row in rows:
        print(row)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        with (args.out / "common_prefix.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
