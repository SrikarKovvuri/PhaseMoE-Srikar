"""Offline per-stage pairing, replay checks and coverage. Raw user text is never needed."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from cross_hardware_validation.benchmarks.serving.common import (
    METRICS,
    digest,
    metrics,
    read,
    write,
)
from cross_hardware_validation.benchmarks.serving.gates import compare
from cross_hardware_validation.benchmarks.serving.reduce import comparisons, group_stats, save


def coverage(folder):
    for mode in ("schedule", "operator"):
        for file in sorted((folder / mode).glob("*/*.json")):
            summary = read(file)
            raw = read(file.with_suffix(".raw.json.gz"))
            rows, steps = raw["rows"], raw["steps"]
            shape = Counter()
            for step in steps:
                shape[str(step["executed"])] += 40
            if dict(shape) != summary["shapes"] or (rows and len(rows) != len(steps) * 40):
                raise ValueError(f"Inconsistent telemetry {file}")
            cohort = [r for r in rows if r["live"] == 8 and r["phase"] == "decode"]
            eligible = [r for r in rows if r["eligible"]]
            if rows and sum(r["activated"] for r in rows) != summary["activated"]:
                raise ValueError("Invalid active count")
            yield dict(
                variant=file.parent.name,
                workload=file.stem,
                mode=summary["mode"],
                calls=summary["invocations"],
                eligible=summary["eligible"],
                activated=summary["activated"],
                fallback=summary["fallback"],
                activation_rate=summary.get("activation_rate"),
                padded=sum(s["live"] != s["executed"] for s in steps) * 40,
                live_t8=summary["live_shapes"].get("8", 0),
                executed_t8=shape["8"],
                t8_decode=len(cohort) if rows else None,
                t8_mean_unique=mean(r["active"] for r in cohort) if cohort else None,
                t8_reduction=mean(r["shared"] / 64 for r in cohort) if cohort else None,
                eligible_active=sum(r["activated"] for r in eligible) if rows else None,
                live_shapes=json.dumps(summary["live_shapes"]),
                shapes=json.dumps(summary["shapes"]),
                paths=json.dumps(summary.get("paths")),
                reasons=json.dumps(summary.get("reasons")),
            )


def verify_gate(folder, variant):
    root = folder / "gates"
    record = read(root / (variant + ".json"))

    def trial(a):
        name = read(root / (a + ".json"))["deployment"]
        return read(root / (name + ".json.gz"))

    observed = trial(variant)
    reference = trial("A")
    if variant == "A":
        observed = read(root / "stock_repeat.json.gz")
    diff = compare(reference, observed)
    if (
        diff != record["auto"]
        or record["auto_exact"] != diff["exact_tokens"]
        or diff["tokens"] != 1024
    ):
        raise ValueError(f"Cannot reproduce {variant} gate")
    if record["triton"] is not None:
        control = read(root / "triton_repeat.json.gz") if variant == "B" else trial("B")
        pair = (observed, control) if variant == "B" else (control, observed)
        if compare(*pair) != record["triton"]:
            raise ValueError(f"Cannot reproduce {variant} vs B gate")
    return record


def trial(folder, file, task, variant, gate):
    result = read(file)
    if result["request_digest"] != digest(task) or result["variant"] != variant:
        raise ValueError("Mismatched trial plan")
    for r, spec in zip(result["requests"], task["requests"], strict=True):
        if (r["id"], r["expected"]) != (spec["id"], spec["n"]) or "tokens" in r:
            raise ValueError("Unrecognized request or unredacted completion")
        if not r["error"] and (r["input_tokens"] != spec["input"] or r["finish"] != "length"):
            raise ValueError("Incomplete request")
        # Phase 2 metrics check token count against delivery times. The actual
        # generated IDs stay private, so recover only their count from chunks.
        r["tokens"] = [0] * sum(r["chunks"])
    m = metrics(result)
    if m != result["metrics"] or result["auto_exact"] != gate["auto_exact"]:
        raise ValueError(f"Invalid metrics {file}")
    launch = read(folder / "deployments" / (result["deployment"] + ".json"))
    captured = launch["startup_status"]["capture_layers"]
    verified = gate["admitted"] and (result["arm"] in ("A", "B") or set(captured) == set(range(40)))
    return dict(
        variant=variant,
        family=task["family"],
        concurrency=task["concurrency"],
        repetition=task["repetition"],
        deployment=result["deployment"],
        verified=verified,
        auto_exact=gate["auto_exact"],
        memory_mib=(result["memory"] or {}).get("used_mib"),
        **m,
    ), [r["output_hash"] for r in result["requests"]]


def pairing(groups, hashes, gates):
    ratios, deltas = [], []
    for (arm, f, c), data in sorted(groups.items()):
        if arm == "A":
            continue
        for baseline in ("A", "B", "C", "D"):
            if (
                baseline == arm
                or (arm == "noise" and baseline != "A")
                or (arm != "noise" and baseline > arm)
            ):
                continue
            ref = groups.get((baseline, f, c), {})
            if not ref:
                continue
            matched = []
            paired = gates[arm]["auto_exact"] and gates[baseline]["auto_exact"]
            if baseline != "A" and arm != "noise":
                paired = paired or bool(
                    gates[arm]["triton"]
                    and gates[arm]["triton"]["exact_tokens"]
                    and (
                        baseline == "B"
                        or (gates[baseline]["triton"] and gates[baseline]["triton"]["exact_tokens"])
                    )
                )
            common = dict(
                variant=arm, baseline=baseline, family=f, concurrency=c, gate_exact=paired
            )
            for rep in sorted(set(data) & set(ref)):
                x, y = ref[rep], data[rep]
                if any(not r["verified"] or r["failures"] for r in (x, y)):
                    continue
                matched.append((x, y))
                a, b = hashes[baseline, f, c, rep], hashes[arm, f, c, rep]
                values = {}
                for k in METRICS:
                    values[k] = (
                        y[k] / x[k] if k in ("tok_s", "req_s") else x[k] / y[k] if y[k] else None
                    )
                deltas.append(
                    dict(
                        **common,
                        repetition=rep,
                        stock_or_control_tok_s=x["tok_s"],
                        tested_tok_s=y["tok_s"],
                        requests=len(a),
                        changed=sum(i != j for i, j in zip(a, b, strict=True)),
                        **values,
                    )
                )
            if matched:
                ratios.append(dict(**common, trials=len(matched), **comparisons(matched)))
    return ratios, deltas


def reduce(folder):
    m = read(folder / "manifest.json")
    variants = list(m["arms"]) + (["noise"] if m["stage"] == "screen" else [])
    groups = defaultdict(dict)
    hashes, gates = {}, {}
    missing, rows = [], []
    for arm in variants:
        if (folder / "gates" / (arm + ".json")).exists():
            gates[arm] = verify_gate(folder, arm)
        if arm not in gates or not gates[arm]["admitted"]:
            continue
        for rep, cells in m["trials"].items():
            for cell, task in cells.items():
                path = folder / "raw" / f"{arm}_{cell}_{rep}.json.gz"
                if not path.exists():
                    missing.append(path.name)
                    continue
                r, h = trial(folder, path, task, arm, gates[arm])
                key = arm, r["family"], r["concurrency"]
                groups[key][int(rep)] = r
                hashes[(*key, int(rep))] = h
                rows.append(r)
    ratios, deltas = pairing(groups, hashes, gates)
    traces = list(coverage(folder))
    for name, data in [
        ("trials", rows),
        ("means", group_stats(groups)),
        ("deltas", deltas),
        ("ratios", ratios),
        ("coverage", traces),
    ]:
        save(folder / (name + ".csv"), data)
    failed = [
        read(path)
        for path in sorted((folder / "attempts").glob("*.json"))
        if read(path)["state"] != "finished"
    ]
    write(
        folder / "audit.json",
        dict(
            stage=m["stage"],
            gates=gates,
            missing_gates=sorted(set(variants) - set(gates)),
            missing_trials=missing,
            trials=len(rows),
            failures=sum(r["failures"] for r in rows),
            bad_deployments=failed,
            verified=sum(r["verified"] for r in rows),
            telemetry=len(traces),
            operator_replays=sum(r["mode"] == "operator" for r in traces),
        ),
    )
    print("reduced", folder, len(rows), "trials", len(missing), "missing", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    reduce(p.parse_args().root)
