"""Rebuild the baseline replication, mechanism estimates and real route frequencies."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
FIVE = (
    "model_default",
    "model_tuned",
    "model_equal_budget",
    "functional_default",
    "functional_tuned",
)


def read(p):
    with gzip.open(p, "rt") as f:
        data = json.load(f)
    assert data["status"] == "complete"
    return data


def write(p, rows):
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def render(paths, out):
    out.mkdir(parents=True, exist_ok=True)
    datasets = [read(p) for p in paths]
    trials = []
    for data in datasets:
        for row in data["rows"]:
            available = row["timing"]["samples_us"]
            checks = row["checks"]
            for scope in ("full", "producer"):
                for mode in ("graph", "eager"):
                    for clock in ("event", "wall"):

                        def sample(tag):
                            key = (
                                tag + "/" + mode if tag in FIVE else tag + "/" + scope + "/" + mode
                            )
                            return available[key][clock]

                        def compare(a, b):
                            lhs, rhs = sample(a), sample(b)
                            return (
                                median(x / y for x, y in zip(lhs, rhs)),
                                median(x - y for x, y in zip(lhs, rhs)),
                            )

                        pairs = [("C", "split"), ("split", "D"), ("C", "D"), ("switch", "D")]
                        if scope == "full":
                            pairs += [("functional_tuned", "switch"), ("five", "D")]
                            if "packed" in checks:
                                pairs += [("five", "packed")]
                        for tag, b in pairs:
                            a = min(FIVE, key=lambda a: compare(a, b)[0]) if tag == "five" else tag
                            ratio, saved = compare(a, b)
                            eligible = all(s["passed"] for name in (a, b) for s in checks[name])
                            trials.append(
                                dict(
                                    kind=row["kind"],
                                    layer=row["layer"],
                                    t=row["live_t"],
                                    executed_t=row["executed_t"],
                                    group=row["group"],
                                    contrast=f"{tag}/{b}",
                                    base=a,
                                    candidate=b,
                                    scope=scope,
                                    mode=mode,
                                    clock=clock,
                                    ratio=ratio,
                                    saved_us=saved,
                                    base_us=median(sample(a)),
                                    candidate_us=median(sample(b)),
                                    valid=eligible,
                                    rounds=len(sample(a)),
                                )
                            )
    grouped = defaultdict(list)
    for r in trials:
        grouped[
            tuple(r[k] for k in ("kind", "layer", "t", "contrast", "scope", "mode", "clock"))
        ].append(r)
    report = []
    for k, rows in grouped.items():
        ratios = [r["ratio"] for r in rows]
        report.append(
            dict(
                zip(("kind", "layer", "t", "contrast", "scope", "mode", "clock"), k),
                trials=len(rows),
                ratio=median(ratios),
                lo=min(ratios),
                hi=max(ratios),
                saved_us=median(r["saved_us"] for r in rows),
                valid=all(r["valid"] for r in rows),
                all5=len(rows) == 5 and min(ratios) >= 1.05 and all(r["valid"] for r in rows),
            )
        )
    write(out / "trials.csv", trials)
    write(out / "contrasts.csv", report)
    census = [r for data in datasets for r in data.get("census", [])]
    if census:
        hist = defaultdict(Counter)
        for r in census:
            key = (r["kind"], r["split"], r["layer"], r["t"])
            for field in ("overlap", "active", "singletons"):
                if r[field] is not None:
                    hist[key + (field,)][r[field]] += 1
        write(
            out / "frequencies.csv",
            [
                dict(
                    kind=kind,
                    split=split,
                    layer=layer,
                    t=t,
                    metric=field,
                    value=value,
                    batches=count,
                    fraction=count / sum(values.values()),
                )
                for (kind, split, layer, t, field), values in hist.items()
                for value, count in sorted(values.items())
            ],
        )
        fail = [
            r
            for r in census
            if not (
                r["router_probs_close"] and r["router_slots_exact"] and r["router_logits_close"]
            )
        ]
        (out / "census_failures.json").write_text(json.dumps(fail, indent=2) + "\n")
    lines = [
        "# Reproducing the T8 router result",
        "",
        "Times include the complete BF16 routed block unless labeled producer. "
        "Each original or newly captured family has five trials with 50 randomized paired rounds. "
        "The extra row at three live tokens verifies the shipped balanced graph "
        "policy with four executed tokens.",
        "",
        "| Inputs | Layer | Contrast | Graph-event ratio [range] | Saved µs | "
        "Graph-wall ratio [range] |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for r in report:
        if r["mode"] != "graph" or r["clock"] != "event" or r["scope"] != "full" or r["t"] != 8:
            continue
        wall = next(
            w
            for w in report
            if all(w[j] == r[j] for j in ("kind", "layer", "t", "contrast", "scope", "mode"))
            and w["clock"] == "wall"
        )

        def cell(z):
            value = f"{z['ratio']:.3f} [{z['lo']:.3f}, {z['hi']:.3f}]"
            return value if z["valid"] else value + " †"

        lines.append(
            f"| {r['kind']} | {r['layer']} | {r['contrast']} | {cell(r)} | "
            f"{r['saved_us']:+.1f} | {cell(wall)} |"
        )
    lines += [
        "",
        "C uses vLLM’s general native assignment. Split runs the same fused projection and "
        "selection as D, writes the IDs to global memory, then runs a standalone "
        "CTA using D’s specialized "
        "writer. D builds the schedule in the selection CTA. Both use four warps. The standalone "
        "writer reloads eight ordered IDs per token and reconstructs its token/expert matrix; its "
        "eight logical token rows compare with 16 masked rows in D. The split/D contrast includes "
        "that materialization and launch. Both call the same final four expert kernels.",
        "",
        "For each trial, five means the fastest complete unchanged control "
        "relative to the candidate. "
        "The packed arm uses the earlier frozen tile for P1_parallel. A dagger "
        "indicates a numerical failure. "
        "The original b656d8f C/D graph-event ratios were 1.070× on original "
        "decode and 1.031× on remixed decode.",
        "",
        "The CSVs include producer-only effects, every trial, both clocks and both modes. "
        "The raw archives also hold exact slot and probability checks, traces, "
        "launch orders, and full timing samples.",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    render(a.archives, a.out)
