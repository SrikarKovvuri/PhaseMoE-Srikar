"""CPU audit of serving traces, trial medians, paired comparisons and transfer estimates."""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .common import METRICS, OTHER, PRIMARY, digest, metrics, quantile, read


def save(file, rows):
    rows = list(rows)
    if rows:
        with file.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def comparisons(samples):
    # Each whole trial is one sampling unit. Never resample individual tokens.
    rng = random.Random(10037)
    result = {}
    for k in METRICS:
        if any(a[k] <= 0 or b[k] <= 0 for a, b in samples):
            # Zero token intervals can occur with a coalesced client stream.
            # Withhold that ratio only, keeping both measured absolute values.
            for suffix in ("", "_min", "_max", "_lo", "_hi"):
                result[k + suffix] = None
            continue
        values = [b[k] / a[k] if k in ("tok_s", "req_s") else a[k] / b[k] for a, b in samples]
        result[k] = median(values)
        result[k + "_min"] = min(values)
        result[k + "_max"] = max(values)
        boot = (
            [median(rng.choices(values, k=len(values))) for _ in range(1500)]
            if len(values) >= 3
            else []
        )
        result[k + "_lo"] = quantile(boot, 0.025)
        result[k + "_hi"] = quantile(boot, 0.975)
    return result


def load_trials(root, manifest):
    for path in sorted((root / "raw").glob("*.json.gz")):
        r = read(path)
        arm, f, c, rep = (r[k] for k in ("variant", "family", "concurrency", "repetition"))
        task = manifest["trials"][str(rep)][f"{f}_c{c}"]
        assert arm in manifest["arms"] and r["request_digest"] == digest(task)
        for req, spec in zip(r["requests"], task["requests"], strict=True):
            assert req["id"] == spec["id"] and req["expected"] == spec["n"]
        m = metrics(r)
        assert m == r["metrics"]
        engine = read(root / "deployments" / (r["deployment"] + ".json"))
        evidence = r.get("capture_status", engine.get("status", []))
        layers = {idx for w in evidence for idx in w.get("capture_layers", [])}
        full = (
            bool(evidence)
            and (arm == "stock" or layers == set(range(16)))
            and r.get("checked_without_tracing", engine.get("same_tokens_without_tracing", False))
        )
        memory = (r.get("memory") or {}).get("used_mib")
        lengths = [req["input_tokens"] for req in r["requests"] if req["input_tokens"]]
        result = dict(
            variant=arm,
            family=f,
            concurrency=c,
            repetition=rep,
            deployment=r["deployment"],
            captured_layers=len(layers),
            verified=full,
            memory_mib=memory,
            min_input=min(lengths, default=None),
            max_input=max(lengths, default=None),
            **m,
        )
        yield result, r["requests"]


def group_stats(groups):
    for (arm, f, c), trials in groups.items():
        clean = [row for row in trials.values() if row["verified"] and not row["failures"]]
        if not clean:
            continue
        memory = [r["memory_mib"] for r in clean if r["memory_mib"] is not None]
        yield dict(
            variant=arm,
            family=f,
            concurrency=c,
            trials=len(clean),
            failures=sum(r["failures"] for r in trials.values()),
            memory_mib=max(memory, default=None),
            **{k: mean(r[k] for r in clean) for k in METRICS},
        )


def compare_groups(groups):
    for (arm, f, c), trials in groups.items():
        for baseline in ("stock", "tuned", "minimal"):
            if baseline == arm or arm == "stock" or (arm == "tuned" and baseline != "stock"):
                continue
            baseline_rows = groups.get((baseline, f, c), {})
            matched = [
                (baseline_rows[r], trials[r])
                for r in sorted(set(trials) & set(baseline_rows))
                if all(v["verified"] and not v["failures"] for v in (baseline_rows[r], trials[r]))
            ]
            if matched:
                yield dict(
                    baseline=baseline,
                    variant=arm,
                    family=f,
                    concurrency=c,
                    trials=len(matched),
                    **comparisons(matched),
                )


def differences(outputs):
    """Time-varying batching may change greedy trajectories even for two stock runs."""
    for (arm, f, c, rep), rows in outputs.items():
        if arm == "stock" or ("stock", f, c, rep) not in outputs:
            continue
        for a, b in zip(outputs["stock", f, c, rep], rows, strict=True):
            assert a["id"] == b["id"]
            if not a["error"] and not b["error"]:
                first = next(
                    (
                        i
                        for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"], strict=True))
                        if x != y
                    ),
                    None,
                )
                yield dict(
                    variant=arm,
                    family=f,
                    concurrency=c,
                    repetition=rep,
                    request_id=a["id"],
                    exact=first is None,
                    first_difference=first,
                    stock_token=a["tokens"][first] if first is not None else None,
                    variant_token=b["tokens"][first] if first is not None else None,
                )


def repeated_prompts(outputs, manifest):
    """Same prompt and generation length under reshuffled orders, within one arm."""
    seen = {}
    for (arm, family, c, rep), rows in sorted(outputs.items()):
        task = manifest["trials"][str(rep)][f"{family}_c{c}"]
        for req, spec in zip(rows, task["requests"], strict=True):
            if req["error"]:
                continue
            key = arm, family, c, spec["text"], spec["n"]
            if key in seen:
                prev = seen[key]
                first = next(
                    (
                        i
                        for i, (x, y) in enumerate(zip(prev["tokens"], req["tokens"], strict=True))
                        if x != y
                    ),
                    None,
                )
                yield dict(
                    variant=arm,
                    family=family,
                    concurrency=c,
                    original=prev["id"],
                    repeat=req["id"],
                    exact=first is None,
                    first_difference=first,
                )
            else:
                seen[key] = req


def coverage(root):
    for folder in sorted((root / "trace").glob("*")):
        for family, c in PRIMARY + OTHER:
            tag = f"{family}_c{c}"
            path = folder / (tag + ".json")
            if not path.exists():
                continue
            t = read(path)
            raw = read(folder / (tag + ".raw.json.gz"))
            cohort = raw["rows"]
            diagnostic = root / "diagnostics" / folder.name / (tag + ".json.gz")
            seconds = read(diagnostic)["seconds"] if diagnostic.exists() else None
            assert sum(t["coverage"].values()) == len(cohort) == t["invocations"]
            assert sum(r["activated"] for r in cohort) == t["activated"]
            active = [r["active"] for r in cohort if r["executed"] == 2 and "active" in r]
            shared = [r["shared"] for r in cohort if r["executed"] == 2 and "shared" in r]
            yield dict(
                variant=folder.name,
                family=family,
                concurrency=c,
                t1=t["coverage"]["T1"],
                t2=t["coverage"]["T2"],
                t3_8=t["coverage"]["T3-8"],
                larger=t["coverage"]["larger"],
                non_moe_forward_us=t["model_us"] - t["moe_us"],
                diagnostic_wall_us=seconds * 1e6 if seconds is not None else None,
                diagnostic_residual_us=(seconds * 1e6 - t["model_us"])
                if seconds is not None
                else None,
                live_t2=t["live_shapes"].get("2", 0),
                padded=sum(r["executed"] != r["live"] for r in cohort),
                shared_t2=mean(shared) if shared else None,
                active_t2=mean(active) if active else None,
                disjoint_t2=shared.count(0),
                prefill=t["phase"].get("prefill", 0),
                decode=t["phase"].get("decode", 0),
                mixed=t["phase"].get("mixed", 0),
                **{
                    k: t[k]
                    for k in (
                        "invocations",
                        "activated",
                        "activation_rate",
                        "eligible",
                        "fallback",
                        "eligible_time_fraction",
                        "model_us",
                        "moe_us",
                        "eligible_us",
                        "observed_routes",
                    )
                },
            )


def transfer(root, ratios, coverage_rows):
    """Forward-only Amdahl estimate using diagnostic events and matched T2 block speeds."""
    path = root.parent / "kernel" / "summary.csv"
    if not path.exists():
        return
    session = read(root / "session.json")
    sel = session["selection"]
    with path.open(newline="", encoding="utf8") as f:
        times = {
            r["arm"]: float(r["latency_us"])
            for r in csv.DictReader(f)
            if r["workload"] == "real_t2" and r["clock"] == "event" and r["latency_us"]
        }
    by = {(r["variant"], r["family"], r["concurrency"]): r for r in coverage_rows}
    for r in ratios:
        b, v, f, c = r["baseline"], r["variant"], r["family"], r["concurrency"]
        if b not in ("stock", "tuned") or v not in ("phase", "minimal", "D"):
            continue
        if (b, f, c) not in by or (b == "stock" and sel.get("controlled")):
            continue
        if v == "minimal" and session.get("minimal_geometry") == "shipped":
            # A matched Bm measurement uses the independently tuned A tile.
            # Do not borrow its speed for the shipped-tile numerical fallback.
            continue
        key = sel["candidate"] if v == "phase" else ("D" if v == "D" else "Bm")
        base = "A" if b == "tuned" else "shipped"
        if key not in times or base not in times:
            continue
        coverage_row = by[b, f, c]
        fraction = coverage_row["eligible_time_fraction"]
        if fraction is None or not 0 <= fraction <= 1:
            continue
        speed = times[base] / times[key]
        yield dict(
            baseline=b,
            variant=v,
            family=f,
            concurrency=c,
            block_speedup=speed,
            f=fraction,
            predicted=1 / (1 - fraction + fraction / speed),
            measured=r["tok_s"],
        )


def reduce(root):
    groups = defaultdict(dict)
    outputs = {}
    manifest = read(root / "manifest.json")
    rows = []
    for row, requests in load_trials(root, manifest):
        key = (row["variant"], row["family"], row["concurrency"])
        rep = row["repetition"]
        assert rep not in groups[key]
        groups[key][rep] = row
        outputs[(*key, rep)] = requests
        rows.append(row)
    cov = list(coverage(root))
    ratios = list(compare_groups(groups))
    save(root / "trials.csv", rows)
    save(root / "means.csv", group_stats(groups))
    save(root / "ratios.csv", ratios)
    save(root / "coverage.csv", cov)
    save(root / "transfer.csv", transfer(root, ratios, cov))
    save(root / "generated.csv", differences(outputs))
    save(root / "within_variant.csv", repeated_prompts(outputs, manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    reduce(p.parse_args().root)
