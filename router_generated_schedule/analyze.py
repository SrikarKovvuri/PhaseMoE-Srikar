"""Summarize paired held-out samples using only the ranking frozen on training groups."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return json.load(f)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_independence(heldout, training):
    train_inputs = defaultdict(set)
    for row in training:
        train_inputs[row["kind"], row["t"]].update(row["x_sha256"])
    seen = defaultdict(set)
    for row in heldout:
        if row["kind"] not in ("decode", "prefill"):
            continue
        key = row["kind"], row["t"]
        initial, alternate = row["x_sha256"]
        if (
            row["group"] in (0, 1)
            or initial == alternate
            or initial in seen[key]
            or train_inputs[key].intersection((initial, alternate))
        ):
            raise ValueError(
                f"Repeated held-out capture or training overlap at {key}, {row['group']}"
            )
        seen[key].add(initial)


def resolve(row, tag):
    return row["aliases"].get(tag, tag)


def identifier(row, tag):
    arm = row["arms"][resolve(row, tag)]
    return (row["t"], tag.split("/")[-1], json.dumps(arm["cfg"], sort_keys=True))


def stress_failures(tests):
    return {
        (r["t"], r["variant"] + ("_parallel" if r["parallel"] else ""))
        for r in tests
        if r["slots_mismatched"] or not r["weights_close"]
    }


def validate_cases(rows):
    downstream, routing, diagnostics = set(), set(), []
    seen = set()
    for row in rows:
        t, group, kind = row["t"], row["group"], row["kind"]
        if (t, kind, group) in seen:
            raise ValueError(f"Duplicate held-out trial: {(t, kind, group)}")
        seen.add((t, kind, group))
        orders, samples = row["timing"]["orders"], row["timing"]["samples_us"]
        for order in orders:
            if len(order) != len(samples) or set(order) != samples.keys():
                raise ValueError("Incomplete or repeated method within a paired round")
        for method, clocks in samples.items():
            for name, arr in clocks.items():
                a = np.asarray(arr)
                if len(a) != len(orders) or not np.all(np.isfinite(a)) or np.any(a <= 0):
                    raise ValueError(f"Invalid {name} timing at {(t, kind, group, method)}")
        for tag, arm in row["arms"].items():
            key = identifier(row, tag)
            for i, v in enumerate(arm["states"]):
                if not v["passed"]:
                    downstream.add(key)
                if not (v["slots_exact"] and v["prob_close"] and v.get("logits_close", True)):
                    routing.add(key[:2])
                diagnostics.append(
                    dict(
                        t=t,
                        kind=kind,
                        group=group,
                        tag=tag,
                        state=i,
                        passed=v["passed"],
                        slots_exact=v["slots_exact"],
                        logits_bitwise=v["logits_bitwise"],
                        logits_close=v.get("logits_close"),
                        prob_close=v["prob_close"],
                        prob_bitwise=v["prob_bitwise"],
                        prob_max_abs=v["prob_max_abs"],
                        logits_max_abs=v["logits_max_abs"],
                        rank8_9_min_gap=v["rank8_9_min_gap"],
                        output_bitwise=v["output_bitwise"],
                        schedule=v["schedule"],
                        native_max_abs=v.get("native_eager", {}).get("max_abs"),
                        fp32_max_abs=v.get("ref_eager", {}).get("max_abs"),
                        fp32_relative_l2=v.get("ref_eager", {}).get("relative_l2"),
                    )
                )
    return downstream, routing, diagnostics


def pairs(t, choice):
    def m(name):
        return "matched/" + name

    yield "untouched/passthrough-default", "default/native", "default/A"
    yield "untouched/passthrough", m("native"), m("A")
    yield "default/tuned-native", "default/native", "tuned/native"
    yield "A/C", m("A"), m("C")
    yield "A/C-parallel", m("A"), m("C_parallel")
    yield "C/C-parallel", m("C"), m("C_parallel")
    yield "A/free-native", m("A"), m("free_native")
    if t == 2:
        for left, right in (
            ("A", "A_group"),
            ("C", "C_group"),
            ("A_group", "B_group"),
            ("C_group", "D_group"),
            ("A_group", "D_group"),
        ):
            yield left + "/" + right, m(left), m(right)
    if t >= 3:
        for left, right in (
            ("A", "B"),
            ("A", "D"),
            ("C", "D"),
            ("A", "D_parallel"),
            ("C_parallel", "D_parallel"),
            ("D", "D_parallel"),
        ):
            yield left + "/" + right, m(left), m(right)
    if t == 8:
        for left, right in (
            ("P0", "P1"),
            ("P0_parallel", "P1_parallel"),
            ("A", "P1"),
            ("A", "P1_parallel"),
            ("P1", "P1_parallel"),
            ("free_native", "free_packed"),
            ("P0", "free_packed"),
            ("P1", "free_packed"),
            ("A", "free_packed"),
        ):
            yield left + "/" + right, m(left), m(right)
    if choice["native"] and choice["candidate"]:
        yield "production/selected", choice["native"], choice["candidate"]
        yield "default/selected", "default/native", choice["candidate"]
        yield "tuned-native/selected", "tuned/native", choice["candidate"]
        for candidate in choice["ranking"]:
            tag = candidate["tag"]
            if not tag.endswith("/native"):
                yield "production/" + tag, choice["native"], tag


@cache
def cluster_indices(n):
    # Enumerate the entire trial-cluster bootstrap distribution for up to six groups.
    if n <= 6:
        return np.array(list(itertools.product(range(n), repeat=n)))
    return np.random.default_rng(41071).integers(n, size=(10000, n))


def interval(x):
    distributions = np.median(np.asarray(x)[cluster_indices(len(x))], axis=1)
    return np.percentile(distributions, (2.5, 97.5)).tolist()


def summarize(rows, selections, stress):
    failed_cfg, failed_router, diagnostics = validate_cases(rows)
    failed_router |= stress_failures(stress)
    trial_rows = []
    for row in rows:
        t = row["t"]
        choice = selections["choices"][str(t)]
        trained = {r["tag"]: r["passed"] for r in choice["ranking"]}
        raw = row["timing"]["samples_us"]
        comparisons = list(pairs(t, choice))
        eligible = [
            r["tag"]
            for r in choice["ranking"]
            if r["passed"]
            and not r["tag"].endswith("/native")
            and identifier(row, r["tag"]) not in failed_cfg
            and identifier(row, r["tag"])[:2] not in failed_router
        ]
        if eligible and choice["native"] and eligible[0] != choice["candidate"]:
            comparisons.append(("production/eligible-secondary", choice["native"], eligible[0]))
        for contrast, base, new in comparisons:
            actual = [resolve(row, tag) for tag in (base, new)]
            if any(tag not in row["arms"] for tag in actual):
                continue
            reasons = set()
            for tag in (base, new):
                key = identifier(row, tag)
                method = key[1].removesuffix("_group")
                if key in failed_cfg:
                    reasons.add("heldout-block:" + tag)
                if (t, method) in failed_router or key[:2] in failed_router:
                    reasons.add("router:" + tag)
                if not trained.get(tag, True):
                    reasons.add("training:" + tag)
            for scope, mode, clock in itertools.product(
                ("full", "producer"), ("graph", "eager"), ("event", "wall")
            ):
                keys = [f"{tag}/{scope}/{mode}" for tag in actual]
                if any(k not in raw for k in keys):
                    continue
                old, candidate = (np.asarray(raw[k][clock]) for k in keys)
                ratio = old / candidate
                trial_rows.append(
                    dict(
                        t=t,
                        kind=row["kind"],
                        contrast=contrast,
                        scope=scope,
                        mode=mode,
                        clock=clock,
                        base=base,
                        candidate=new,
                        group=row["group"],
                        rounds=len(old),
                        baseline_us=np.median(old),
                        candidate_us=np.median(candidate),
                        speedup=np.median(ratio),
                        delta_us=np.median(old - candidate),
                        removal_fraction=np.median((old - candidate) / old),
                        budget_us=np.median(old / 1.05 - candidate),
                        valid=not reasons,
                        reason=",".join(sorted(reasons)),
                    )
                )
    index = defaultdict(list)
    for r in trial_rows:
        index[tuple(r[k] for k in ("t", "kind", "contrast", "scope", "mode", "clock"))].append(r)
    summary = []
    for _, entries in sorted(index.items()):
        entry = entries[0]
        result = {
            k: entry[k]
            for k in ("t", "kind", "contrast", "scope", "mode", "clock", "base", "candidate")
        }
        for name in (
            "baseline_us",
            "candidate_us",
            "delta_us",
            "speedup",
            "removal_fraction",
            "budget_us",
        ):
            result[name] = float(np.median([r[name] for r in entries]))
        speedups = [r["speedup"] for r in entries]
        lo, hi = interval(speedups)
        delta_lo, delta_hi = interval([r["delta_us"] for r in entries])
        eligible = all(r["valid"] for r in entries)
        complete = {r["group"] for r in entries} == set(range(2, 7)) and all(
            r["rounds"] >= 50 for r in entries
        )
        result.update(
            trials=len(entries),
            min_rounds=min(r["rounds"] for r in entries),
            speedup_min=min(speedups),
            speedup_max=max(speedups),
            ci_low=lo,
            ci_high=hi,
            delta_ci_low=delta_lo,
            delta_ci_high=delta_hi,
            valid=eligible,
            complete=complete,
            win=eligible and complete and min(speedups) >= 1.05,
            reason=",".join(sorted({r["reason"] for r in entries if r["reason"]})),
        )
        summary.append(result)
    return trial_rows, summary, diagnostics


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)


def markdown(rows, checks, choices):
    full = [r for r in rows if r["scope"] == "full"]
    wall = [r for r in full if r["mode"] == "graph" and r["clock"] == "event"]
    headings = ("A/D", "C/D", "P0/P1", "production/selected")
    real = {"decode", "prefill"}

    def wins(contrast, mode, clock):
        cases = [
            r
            for r in full
            if r["kind"] in real
            and r["mode"] == mode
            and r["clock"] == clock
            and r["contrast"] == contrast
        ]
        if not cases or not any(r["complete"] for r in cases):
            return "incomplete"
        return ", ".join(f"{r['kind']} T{r['t']}" for r in cases if r["win"]) or "none"

    lines = [
        "# Routed expert block results",
        "",
        "## Decision",
        "",
        "The production comparator here is the unchanged public vLLM Triton expert operator, "
        "with the router included. Model-factory and SGLang measurements are separate. "
        "Five-trial wins on independent decode and contiguous prefill inputs follow. "
        "Each win requires at least 1.05× in every eligible trial.",
        "",
        "| Comparison | Graph event | Graph wall | Eager event | Eager wall |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in headings:
        cells = [wins(c, m, k) for m in ("graph", "eager") for k in ("event", "wall")]
        lines.append("| " + " | ".join((c, *cells)) + " |")
    lines += [
        "",
        "## Complete block, CUDA Graph GPU events",
        "",
        "Each cell gives the median trial speedup. Parentheses give the five-trial range. "
        "A dagger marks a failed numerical eligibility check.",
        "",
        "| Input | T | A/D | C/D | P0/P1 | Production / selected | Saved µs vs production |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by = {(r["kind"], r["t"], r["contrast"]): r for r in wall}

    def cell(r):
        if r is None:
            return "—"
        return f"{r['speedup']:.3f} ({r['speedup_min']:.3f}–{r['speedup_max']:.3f})" + (
            "" if r["valid"] else "†"
        )

    for kind, t in sorted({(r["kind"], r["t"]) for r in wall}):
        results = [by.get((kind, t, c)) for c in headings]
        delta = f"{results[-1]['delta_us']:+.2f}" if results[-1] else "—"
        lines.append("| " + " | ".join([kind, str(t), *(cell(r) for r in results), delta]) + " |")
    producer = {
        (r["kind"], r["t"], r["contrast"]): r
        for r in rows
        if (r["scope"], r["mode"], r["clock"]) == ("producer", "graph", "event")
    }
    lines += [
        "",
        "## Where the time changed",
        "",
        "Each cell gives independently measured µs saved, complete block / producer only, "
        "with frozen downstream settings and graph GPU events. Positive numbers favor the "
        "second method. Free-native / free-packed measures the downstream reader difference "
        "with both producers free.",
        "",
        "| Input | T | A/B | A/C | C/D | P0/P1 | Free-native / free-packed µs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind, t in sorted({(r["kind"], r["t"]) for r in wall}):
        cells = []
        for c in ("A/B", "A/C", "C/D", "P0/P1"):
            a, b = by.get((kind, t, c)), producer.get((kind, t, c))
            cells.append(f"{a['delta_us']:+.2f} / {b['delta_us']:+.2f}" if a and b else "—")
        reader = by.get((kind, t, "free_native/free_packed"))
        cells.append(f"{reader['delta_us']:+.2f}" if reader else "—")
        lines.append("| " + " | ".join((kind, str(t), *cells)) + " |")
    lines += [
        "",
        "## Frozen head-to-head choices",
        "",
        "| T | Strongest native on training | Selected alternative on training |",
        "| ---: | --- | --- |",
    ]
    for t in sorted(choices["choices"], key=int):
        r = choices["choices"][t]
        lines.append(
            f"| {t} | {r['native'] or 'none eligible'} | {r['candidate'] or 'none eligible'} |"
        )
    lines += [
        "",
        "## Upper bound with free routing and metadata",
        "",
        "A and free-native use the same grouped or direct downstream kernels. At T8, "
        "free-packed uses the packed reader. The budget is the median paired value of "
        "`A / 1.05 − free` in µs. A negative value misses the target with the producer free.",
        "",
        "| Input | T | Native reduction | Budget µs | Packed reduction | Packed budget µs |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind, t in sorted({(r["kind"], r["t"]) for r in wall}):
        r = by.get((kind, t, "A/free-native"))
        if not r:
            continue
        p = by.get((kind, t, "A/free_packed"))
        pc = f"{100 * p['removal_fraction']:.2f}% | {p['budget_us']:+.2f}" if p else "— | —"
        lines.append(
            f"| {kind} | {t} | {100 * r['removal_fraction']:.2f}% | {r['budget_us']:+.2f} | {pc} |"
        )
    bad = sum(not c["passed"] for c in checks)
    route_errors = sum(not c["slots_exact"] for c in checks)
    failures = [
        f"- {c['kind']} T{c['t']}, group {c['group']}, state {c['state']}, {c['tag']}: "
        f"max BF16 logit difference {c['logits_max_abs']:.8g}, max selected-weight "
        f"difference {c['prob_max_abs']:.8g}, exact slot order {c['slots_exact']}."
        for c in checks if not c["passed"]
    ]
    lines += [
        "",
        "## Reading the paired data",
        "",
        f"{len(checks)} held-out arm/state checks ran. {bad} failed. "
        f"{route_errors} checks had a different expert ID or slot order. "
        "An ordered-route or selected-weight failure disqualifies that producer at that T. "
        "A full-block failure disqualifies its method/configuration at that T across captures.",
        "",
        *failures,
        "",
        "Ratios and signed deltas are computed within randomized rounds. Each trial contributes "
        "one median to the reported median across trials. The CSV includes the complete paired "
        "trial range and a 95% percentile bootstrap interval obtained by resampling whole trials. "
        "With five clusters the 2.5th and 97.5th percentiles equal the smallest and largest "
        "trial medians. Positive deltas give µs saved per block.",
        "",
        "The head-to-head selection used only two training groups and complete graph GPU events. "
        "The selected pair is fixed for both clocks, both execution modes and all held-out inputs. "
        "A/D measures the whole router change, C/D adds scheduling to the same projection/top-k, "
        "P0/P1 moves the compact writer into that router, and A/B starts from native logits. "
        "Per-round producer and full-block results remain separate.",
        "",
        "Earlier PhaseMoE scale-4 stress tests recorded eleven failures against the unrounded FP32 "
        "oracle across T1/T8, including the historical grouped baseline. The largest absolute "
        "difference was 0.0550. [Earlier stress report](../../block_study/REPORT.md)",
        "",
        "The CSVs include all measured clocks, modes and matched contrasts, the parallel designs, "
        "the native pass-through, free-reader and T2 forced-group controls. The per-trial CSV "
        "includes raw median latency for both methods. If the frozen choice fails on held-out "
        "inputs, the secondary contrast selects the first still-eligible method in the frozen "
        "training ranking, without consulting held-out latency.",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", nargs="+", type=Path)
    p.add_argument("--selection", type=Path, default=HERE / "selection.json")
    p.add_argument("--selection-archive", type=Path, default=HERE / "raw/selection.json.gz")
    p.add_argument("--stress", type=Path, default=HERE / "raw/producer_correctness.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    selected = read(args.selection)
    selection_hash = digest(args.selection)
    if digest(args.selection_archive) != selected["archive_sha256"]:
        raise ValueError("Selection file refers to a different training archive")
    if digest(args.stress) != selected["producer_correctness_sha256"]:
        raise ValueError("Producer correctness evidence changed since the training-only selection")
    raw = []
    for path in args.archives:
        data = read(path)
        if data["status"] != "complete" or data["frozen_sha256"] != selected["frozen_sha256"]:
            raise ValueError(f"Unfinished archive or unexpected configuration freeze in {path}")
        if data["selection_sha256"] != selection_hash:
            raise ValueError(f"Confirmation used a different training-only selection in {path}")
        raw.extend(data["rows"])
    verify_independence(raw, read(args.selection_archive)["rows"])
    trials, summary, checks = summarize(raw, selected, read(args.stress))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "paired_trials.csv", trials)
    write_csv(args.output / "contrasts.csv", summary)
    write_csv(args.output / "checks.csv", checks)
    (args.output / "RESULTS.md").write_text(markdown(summary, checks, selected), encoding="utf-8")
    print(f"{len(trials)} paired trials; {len(summary)} contrasts; {len(checks)} numerical checks")


if __name__ == "__main__":
    main()
