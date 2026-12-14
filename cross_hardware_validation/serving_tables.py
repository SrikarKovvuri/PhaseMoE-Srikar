"""Render existing Phase 2B reductions, without launching a worker or re-running inference."""

import argparse
import csv
from pathlib import Path

from .benchmarks.serving.common import read

NA = "—"
INTRO = """# Full-model OLMoE measurements

Each study uses its own stock engine. C is client concurrency. The follow-up reuses some
prompts and measures C2 separately. A is the tuned baseline, B changes native dispatch,
C builds the schedule separately, D groups implicitly and E combines routing with scheduling.

- **Paired ratios** show the median [range] across matched trials. Throughput uses test
  divided by reference and latency uses reference divided by test. Above 1 is faster.
  Bold P95 medians below 1 flag slower tails. Fewer than three pairs are exploratory.
- **Absolute values** average trial statistics. Latency cells show P50 / P95 in ms for
  inter-token gaps (ITL), time per output token (TPOT), time to first token (TTFT)
  and completion (E2E). Memory is the largest post-trial sample including reserved cache.
- **Coverage** comes from separate diagnostic replays. T counts executed tokens after
  padding. Activation divides optimized MoE layer calls by all calls. Non-mixed diagnostic
  generations stop at 48 tokens.
- **Amdahl estimates** use the reference’s eligible share of model-forward time and the
  real T2 block event ratio. They omit costs outside the forward pass.
- **Numerical checks** compare 12-token greedy outputs and, where collected, four fixed
  pairs of 128-token outputs. Short route counts use aligned sampled rows. Any token
  difference marks a changed request. Repeat controls match prompt, length and workload.
- **†** means diagnostic timing only. A failed generation check rules out a verified
  performance claim. Passing checks cover only the tested prompts. A dash means unavailable.
"""


def rows(folder, stem):
    file = folder / (stem + ".csv")
    if not file.exists():
        return []
    with file.open(encoding="utf8", newline="") as f:
        data = list(csv.DictReader(f))
    return sorted(data, key=lambda r: (r["family"], int(r["concurrency"]), r["variant"]))


def table(title, header, data):
    body = ["| " + " | ".join(map(str, row)) + " |" for row in data]
    if not body:
        return ""
    line = "| " + header + " |"
    sep = "|" + "---|" * (header.count("|") + 1)
    return "\n".join([f"### {title}", "", line, sep, *body, ""])


def fmt(value, spec=".2f"):
    return format(float(value), spec) if value not in (None, "") else NA


def ratio(r, k):
    if not r.get(k):
        return NA
    mid, lo, hi = [float(r[k + suffix]) for suffix in ("", "_min", "_max")]
    text = f"{mid:.3f}"
    if k.endswith("p95_ms") and round(mid, 3) < 1:
        text = f"**{text}**"
    return f"{text} [{lo:.3f}–{hi:.3f}]"


def workload(r):
    return f"{r['family'].title()} C{r['concurrency']}"


def percentiles(r, k):
    return " / ".join(fmt(r[f"{k}_p{p}_ms"]) for p in (50, 95))


def checks(folder, session, audit, gates, label):
    # Cross-reference later rejections only for the same frozen selection and geometry.
    follow = folder.parent / "boundary"
    file = follow / "session.json"
    later = read(file) if file.exists() else {}
    rejected, data = set(), []
    for arm, gate in gates.items():
        g = audit.get("gates", {}).get(arm, {})
        routes = g.get("sampled_routes", {})
        lock = follow / f"locked_{arm}.json"
        extended = NA
        same_tile = arm != "minimal" or later.get("minimal_geometry") == session.get(
            "minimal_geometry"
        )
        if lock.exists() and later.get("selection") == session["selection"] and same_tile:
            result = read(lock)
            changes = [d for pair in result["pairs"] for d in pair["first_differences"]]
            extended = "Pass" if result["passed"] else f"Fail · {len(changes)}/8 changed"
            if not result["passed"]:
                rejected.add(arm)
                if changes:
                    extended += f", first at token {1 + min(d['step'] for d in changes)}"
        if session.get("controlled") and arm in session.get("accuracy", {}):
            flags = session["accuracy"][arm]
            extended = " / ".join(
                k + (" pass" if v else " fail") for k, v in flags.items()
            )
            if not flags["stock"] or not flags.get("tuned", True):
                rejected.add(arm)
        if not gate["passed"] or g.get("reproduced") is False:
            rejected.add(arm)
        drift = audit.get("divergence", {}).get(arm, {}).get("all")
        paired, repeat = NA, NA
        if drift:
            paired = f"{drift['changed']}/{drift['requests']}"
            p = drift["repeat_subset"]
            if p["requests"]:
                repeat = (
                    f"{p['stock_changed']} / {p['tested_changed']} / "
                    f"{p['paired_changed']} of {p['requests']}"
                )
        data.append(
            [
                label(arm),
                "Pass" if gate["passed"] else "Fail",
                routes.get("exact", NA),
                routes.get("order_only", NA),
                routes.get("membership", NA),
                extended,
                paired,
                repeat,
            ]
        )
    return rejected, table(
        "Numerical checks",
        "Path | Short | Exact rows | Order only | Membership changed | Longer C2 | "
        "Changed vs stock | Repeats, stock / test / paired",
        data,
    )


def transfer(folder, session, ratios, coverage):
    """Use the reducer first. Derive follow-up ratios only at exactly measured tiles."""
    data = rows(folder, "transfer")
    if folder.name != "boundary":
        return data
    kernel = folder.parent / "kernel"
    sel = session["selection"]
    if not all((kernel / f).is_file() for f in ("selection.json", "summary.csv")):
        return data
    if sel.get("controlled") or read(kernel / "selection.json") != sel:
        return data
    with (kernel / "summary.csv").open(encoding="utf8", newline="") as f:
        times = {
            r["arm"]: float(r["latency_us"])
            for r in csv.DictReader(f)
            if r["workload"] == "real_t2"
            and r["clock"] == "event"
            and r["latency_us"]
            and r["correct"] == "True"
        }
    for r in ratios:
        v = r["variant"]
        if r["baseline"] != "stock" or v not in ("minimal", "D"):
            continue
        if any(d["variant"] == v and d["baseline"] == "stock" for d in data):
            continue
        key = "D"
        if v == "minimal":
            key = "Bm" if sel["stock"] == sel["shipped"] else "B"
            if key == "B" and sel["configs"].get("B") != sel["shipped"]:
                continue
        baseline = next(
            (d for d in coverage if d["variant"] == "stock" and workload(d) == workload(r)), None
        )
        if (
            not baseline
            or not baseline["eligible_time_fraction"]
            or not {"shipped", key} <= times.keys()
        ):
            continue
        frac, gain = float(baseline["eligible_time_fraction"]), times["shipped"] / times[key]
        if 0 <= frac <= 1:
            data.append(
                dict(
                    r,
                    f=frac,
                    block_speedup=gain,
                    predicted=1 / (1 - frac + frac / gain),
                    measured=r["tok_s"],
                )
            )
    return data


def section(folder):
    session = read(folder / "session.json")
    audit = read(folder / "audit.json") if (folder / "audit.json").exists() else {}
    gates = read(folder / "gates.json")
    names = dict(
        stock="Stock",
        tuned="A",
        minimal=f"B ({session['minimal_geometry']})",
        phase=session["selection"]["candidate"] or "Candidate",
    )
    rejected, gate_table = checks(folder, session, audit, gates, lambda a: names.get(a, a))

    def label(arm):
        return names.get(arm, arm) + ("†" if arm in rejected else "")

    def pair(r):
        return label(r["variant"]) + " / " + label(r["baseline"])

    scope = "C2 follow-up" if folder.name == "boundary" else "Primary study"
    gpu = folder.parent.name
    trials = audit.get("trials", {})
    checked = (
        f"{trials['verified']}/{trials['expected']} trials checked"
        if trials
        else "Trial audit unavailable"
    )
    status = "complete" if audit.get("complete") else "incomplete"
    backend = (
        "Stock uses automatic selection. Other paths force Triton."
        if session.get("controlled")
        else "All paths use the automatic backend."
    )
    parts = [
        f"## {gpu.upper()} · {scope}",
        f"[Saved evidence](../{gpu}/{folder.name}/) · {checked} · audit {status}. {backend}",
    ]
    if rejected:
        parts.append(
            "**Numerical diagnostics only** for "
            + ", ".join(label(a) for a in sorted(rejected))
            + "."
        )
    if session.get("controlled"):
        parts.append(
            "Short compares with automatic stock. Longer C2 lists agreement with each "
            "control across all fixed checks. For a path disagreeing with automatic stock, "
            "only the within-Triton contrast is interpretable if it matched tuned A."
        )
    if audit.get("issues"):
        parts.append("Audit findings include " + " · ".join(audit["issues"]) + ".")
    parts.append(gate_table)
    ratios, means, cov, trials = [
        rows(folder, k) for k in ("ratios", "means", "coverage", "trials")
    ]
    failed = sum(int(r["failures"]) for r in trials)
    incomplete = sum(r["state"] != "complete" for r in session["launched"])
    if trials:
        parts.append(f"{failed} failed timed requests and {incomplete} incomplete deployments.")
    keys = ("tok_s", "itl_p50_ms", "itl_p95_ms", "ttft_p95_ms", "e2e_p95_ms")
    changes = [[workload(r), pair(r), r["trials"], *(ratio(r, k) for k in keys)] for r in ratios]
    absolute = []
    for r in means:
        values = [percentiles(r, k) for k in ("itl", "tpot", "ttft", "e2e")]
        base = [workload(r), label(r["variant"]), r["trials"], fmt(r["tok_s"]), fmt(r["req_s"])]
        absolute.append([*base, *values, r["memory_mib"] or NA, r["failures"]])
    counts = ("t1", "t2", "t3_8", "larger", "live_t2", "padded", "eligible", "activated")
    shapes = []
    for r in cov:
        n = [r[k] for k in counts]
        shapes.append(
            [workload(r), label(r["variant"]), *n, fmt(r["activation_rate"], ".2%"), r["fallback"]]
        )
    predictions = []
    for r in transfer(folder, session, ratios, cov):
        block, frac = fmt(r["block_speedup"], ".4f"), fmt(r["f"], ".2%")
        predictions.append(
            [
                workload(r),
                pair(r),
                block,
                frac,
                fmt(r["predicted"], ".4f"),
                fmt(r["measured"], ".4f"),
            ]
        )
    parts += [
        table(
            "Paired ratios",
            "Workload | Test / reference | Pairs | Tok/s | ITL P50 | ITL P95 | TTFT P95 | E2E P95",
            changes,
        ),
        table(
            "Absolute measurements",
            "Workload | Path | Trials | Tok/s | Req/s | ITL | TPOT | TTFT | E2E | MiB | Failures",
            absolute,
        ),
        table(
            "Executed shapes and activation",
            "Workload | Path | T1 | T2 | T3–8 | T9+ | Live T2 | Padded | Eligible | "
            "Active | Rate | Fallback",
            shapes,
        ),
        table(
            "Amdahl projection",
            "Workload | Test / reference | T2 block | Eligible time | Predicted | Tok/s ratio",
            predictions,
        ),
    ]
    return "\n\n".join(p.rstrip() for p in parts if p)


def render(results):
    studies = [
        results / gpu / phase for phase in ("serving", "boundary") for gpu in ("l40s", "h100")
    ]
    parts = [
        section(p) for p in studies if (p / "session.json").exists() and (p / "gates.json").exists()
    ]
    if not parts:
        raise ValueError("No local study found. Pull the per-GPU serving results first.")
    return "\n\n".join([INTRO.rstrip(), *parts]) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    results = p.parse_args().results
    dest = results / "comparison" / "serving.md"
    text = render(results)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf8")
    print(dest)
