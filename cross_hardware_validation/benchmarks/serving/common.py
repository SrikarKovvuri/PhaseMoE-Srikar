"""Shared request plans, raw files, and streaming metrics. CPU only."""

import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from cross_hardware_validation.workloads.serving import requests

PRIMARY = [("decode", c) for c in (1, 2, 4, 8)]
OTHER = [("long", 2), ("long", 8), ("mixed", 2), ("mixed", 4), ("mixed", 8), ("similar", 2)]
METRICS = (
    "tok_s",
    "req_s",
    "itl_p50_ms",
    "itl_p95_ms",
    "tpot_p50_ms",
    "tpot_p95_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
)


def read(path):
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    text = json.dumps(data, allow_nan=False, indent=2 if path.suffix != ".gz" else None)
    op = gzip.open if path.suffix == ".gz" else open
    with op(tmp, "wt", encoding="utf-8") as f:
        f.write(text + "\n")
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def plan(family, c, rep, n, diagnostic=False):
    rows = requests(family, c, rep, n)
    if diagnostic and family != "check":
        for row in rows:
            if family != "mixed":
                row["n"] = min(row["n"], 48)
    return dict(family=family, concurrency=c, repetition=rep, requests=rows)


def quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    x = q * (len(ordered) - 1)
    i = math.floor(x)
    return ordered[i] + (x - i) * (ordered[math.ceil(x)] - ordered[i])


def metrics(trial):
    """All requests share a single steady host clock. TPOT excludes TTFT."""
    rows = [r for r in trial["requests"] if not r.get("error")]
    elapsed = trial["seconds"]
    if elapsed <= 0:
        raise ValueError("Nonpositive trial duration")
    out = dict(requests=len(rows), failures=len(trial["requests"]) - len(rows), seconds=elapsed)
    totals = dict(itl=[], ttft=[], e2e=[], tpot=[])
    merged = 0
    n = 0
    for r in rows:
        times = r["arrivals_ms"]
        if len(times) != r["expected"] or len(times) != len(r["tokens"]):
            raise ValueError("Incomplete token stream")
        if not times or times != sorted(times) or not all(math.isfinite(v) for v in times):
            raise ValueError("Invalid arrival timestamps")
        totals["ttft"].append(times[0])
        totals["e2e"].append(r["e2e_ms"])
        # Sequential tokens in one merged delta arrived together at the client.
        # Retain those zero-length intervals and report the coalesced count.
        merged += len(times) - len(r["chunks"])
        totals["itl"].extend(b - a for a, b in zip(times, times[1:]))
        if len(times) > 1:
            totals["tpot"].append((times[-1] - times[0]) / (len(times) - 1))
        n += len(times)
    out.update(tok_s=n / elapsed, req_s=len(rows) / elapsed, coalesced=merged, tokens=n)
    for k, times in totals.items():
        out[k + "_p50_ms"] = quantile(times, 0.5)
        out[k + "_p95_ms"] = quantile(times, 0.95)
        out[k + "_mean_ms"] = mean(times) if times else None
    return out


def schedule(arms, repetitions):
    """Reverse arm order on alternate repetitions. Merge adjacent identical starts."""
    jobs = []
    for rep in range(repetitions):
        for arm in arms if rep % 2 == 0 else reversed(arms):
            if not jobs or jobs[-1][0] != arm:
                jobs.append((arm, []))
            jobs[-1][1].append(rep)
    return jobs
