"""Offline Phase 2B integrity checks. No inference, retiming or changes to the gates.

python -m cross_hardware_validation.benchmarks.serving.audit \
    --root cross_hardware_validation/results/l40s/serving
Reads original diagnostics and trials. Only audit.json is written.
"""

import argparse
import math
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from .common import PRIMARY, digest, metrics, plan, read, schedule, write
from .gates import evaluate, outputs, trace

BAD_INPUT = (ValueError, OSError, EOFError, KeyError, IndexError, TypeError, zlib.error)
SHAPE = ("step", "layer", "phase", "live", "executed")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_trial(raw, arm, task):
    require(raw["variant"] == arm, "variant mismatch")
    require(raw["request_digest"] == digest(task), "prompt plan digest mismatch")
    for k in ("family", "concurrency", "repetition"):
        require(raw[k] == task[k], f"wrong {k}")
    for spec, r in zip(task["requests"], raw["requests"], strict=True):
        require(spec["id"] == r["id"] and spec["n"] == r["expected"], "request mismatch")
        require(not r["error"], f"{r['id']} failed: {r['error']}")
        require(r["input_tokens"] > 0 and r["finish"] == "length", "incomplete generation")
        require(sum(r["chunks"]) == len(r["tokens"]), "invalid stream chunk count")
        require(all(isinstance(x, int) and 0 <= x < 50304 for x in r["tokens"]), "bad token ID")
        if task["family"] == "check":
            for token, scores in zip(r["tokens"], r["logprobs"], strict=True):
                require(
                    str(token) in scores and all(map(math.isfinite, scores.values())), "bad scores"
                )
    for k, value in metrics(raw).items():
        require(math.isclose(value, raw["metrics"][k], rel_tol=1e-11, abs_tol=1e-9), f"bad {k}")


def check_trace(root, arm, tag):
    """Raw rows store occupancy histograms. Only the summary retains ordered IDs."""
    t = trace(root, arm, tag)
    raw = read(root / "trace" / arm / (tag + ".raw.json.gz"))
    rows, steps = raw["rows"], raw["steps"]
    require(len(steps) == t["steps"] and t["tag"] == tag, "wrong step count or tag")
    require(len(rows) == t["invocations"] == 16 * len(steps) > 0, "missing layers")
    require(sum(r["activated"] for r in rows) == t["activated"], "wrong activation count")
    require(sum(r["eligible"] for r in rows) == t["eligible"], "wrong eligibility count")
    require(t["fallback"] == len(rows) - t["activated"], "wrong fallback count")
    samples = []
    for i, r in enumerate(rows):
        step, layer = divmod(i, 16)
        require((r["step"], r["layer"]) == (step, layer), "wrong invocation order")
        for k in ("step", "phase", "executed", "live"):
            require(r[k] == steps[step][k], f"step disagrees on {k}")
        if layer in (0, 8, 15) and r["executed"] <= 8 and "histogram" in r:
            samples.append(r)
    for r, sample in zip(samples, t["routes"], strict=True):
        require(all(r[k] == sample[k] for k in SHAPE), "misaligned sample")
        ids = sample["ids"]
        require(len(ids) == r["live"], "wrong number of live routing rows")
        for x in ids:
            require(len(x) == len(set(x)) == 8 and all(0 <= i < 64 for i in x), "invalid top-8")
        loads = Counter(i for x in ids for i in x)
        histogram = Counter(loads[i] for i in range(64))
        require(
            [histogram[i] for i in range(max(histogram) + 1)] == r["histogram"], "wrong occupancy"
        )
    return t


def route_changes(a, b):
    """Compare ordered top-8 IDs only for aligned sampled steps and live row positions."""
    aligned = [tuple(s[k] for k in SHAPE) for s in a] == [tuple(s[k] for k in SHAPE) for s in b]
    result = dict(reference_samples=len(a), tested_samples=len(b), aligned=aligned)
    if not aligned or not a:
        return dict(**result, comparable_rows=0)
    counts = dict(exact=0, order_only=0, membership=0)
    examples = {}
    for x, y in zip(a, b, strict=True):
        for i, (old, new) in enumerate(zip(x["ids"], y["ids"], strict=True)):
            if old == new:
                kind = "exact"
            elif set(old) == set(new):
                kind = "order_only"
            else:
                kind = "membership"
            counts[kind] += 1
            if kind != "exact" and kind not in examples:
                examples[kind] = dict(
                    step=x["step"], layer=x["layer"], row=i, stock=old, tested=new
                )
    return dict(**result, **counts, comparable_rows=sum(counts.values()), first=examples)


def audit_gate(root, arm, recorded):
    if not recorded.get("cases") and not recorded["passed"]:
        return dict(passed=False, reproduced=None, reason=recorded.get("reason"))
    replay = evaluate(root, arm)
    details = {}
    for tag, case in replay["cases"].items():
        c = int(tag.split("_c")[-1])
        task = plan("check", c, 0, c)
        observed = []
        alt = "repeat_c2" if arm == "stock" else tag
        for variant, key in (("stock", tag), (arm, alt)):
            validate_trial(outputs(root, variant, key), variant, task)
            observed.append(check_trace(root, variant, key)["routes"])
        details[tag] = dict(
            tokens=case["tokens"],
            exact_tokens=case["exact_tokens"],
            comparable_logprobs=case["comparable_logprobs"],
            max_abs_logprob=case["max_abs_logprob"],
            first_differences=case["first_differences"],
            sampled_routes=route_changes(*observed),
        )
    t = check_trace(root, arm, "decode_c2")
    route_totals = {
        k: sum(case["sampled_routes"].get(k, 0) for case in details.values())
        for k in ("comparable_rows", "exact", "order_only", "membership")
    }
    return dict(
        passed=replay["passed"],
        reproduced=recorded == replay,
        cases=details,
        captured_layers=replay["captured_layers"],
        tokens=sum(r["tokens"] for r in details.values()),
        exact_tokens=all(r["exact_tokens"] for r in details.values()),
        sampled_routes=route_totals,
        c2_invocations=t["invocations"],
        c2_activated=t["activated"],
        c2_eligible=t["eligible"],
        c2_fallback=t["fallback"],
    )


def verified_trial(root, name, arm, task, deployment):
    r = read(root / "raw" / name)
    validate_trial(r, arm, task)
    require(r["deployment"] == deployment, "wrong deployment")
    engine = read(root / "deployments" / (deployment + ".json"))
    require(engine["variant"] == arm and not engine["diagnostic"], "wrong engine")
    require(r["checked_without_tracing"] and engine["same_tokens_without_tracing"], "C2 failed")
    layers = {i for worker in r["capture_status"] for i in worker["capture_layers"]}
    require(r["capture_status"] and (arm == "stock" or layers == set(range(16))), "capture failed")
    return r["requests"]


def audit_trials(root, m, issues):
    arms = m["arms"]
    if not m["trials"] or "stock" not in arms or len(arms) != len(set(arms)):
        issues.append("Incomplete manifest or duplicate arm")
    expected_schedule = schedule(arms, len(m["trials"]))
    if digest(m["launches"]) != digest(expected_schedule):
        issues.append("Manifest differs from the planned alternating order")
    jobs = {}
    for i, (arm, reps) in enumerate(m["launches"]):
        for rep in reps:
            jobs[arm, rep] = f"timed_{i}_{arm}"
    expected = set()
    validated = {}
    invalid = {}
    found = {p.name for p in (root / "raw").glob("*.json.gz")}
    for rep, cells in m["trials"].items():
        if m.get("scope") == "boundary":
            if set(cells) != {"decode_c2"}:
                issues.append("Supplement should contain exactly decode_c2")
        elif not all(f"{f}_c{c}" in cells for f, c in PRIMARY):
            issues.append(f"Missing primary workload in repetition {rep}")
        for cell, task in cells.items():
            for arm in arms:
                name = f"{arm}_{cell}_{rep}.json.gz"
                expected.add(name)
                if name not in found:
                    continue
                try:
                    require(task["repetition"] == int(rep), "manifest repetition mismatch")
                    require(
                        f"{task['family']}_c{task['concurrency']}" == cell, "wrong manifest cell"
                    )
                    deployment = jobs[arm, int(rep)]
                    rows = verified_trial(root, name, arm, task, deployment)
                    validated[arm, cell, int(rep)] = rows
                except BAD_INPUT as exc:
                    invalid[name] = str(exc)
    if invalid or found - expected:
        issues.append("Invalid or unexpected trial files")
    coverage = dict(
        expected=len(expected),
        verified=len(validated),
        missing=sorted(expected - found),
        unexpected=sorted(found - expected),
        invalid=invalid,
    )
    return coverage, validated


def paired_outputs(m, verified, arm):
    """Repeat controls use the same prompt, output length and cell in both arms."""
    previous = {}
    for rep in sorted(m["trials"], key=int):
        for cell, task in m["trials"][rep].items():
            a = verified.get(("stock", cell, int(rep)))
            b = verified.get((arm, cell, int(rep)))
            if not a or not b:
                continue
            for spec, x, y in zip(task["requests"], a, b, strict=True):
                require(x["input_tokens"] == y["input_tokens"], "prompt token count mismatch")
                key = cell, spec["text"], spec["n"]
                pair = (x["tokens"], y["tokens"])
                yield cell, spec["id"], pair, previous.get(key)
                previous.setdefault(key, pair)


def summarize(pairs):
    """Compare stock drift and implementation drift on the same repeat subset."""
    mismatch = []
    repeated = Counter()
    for rid, (a, b), earlier in pairs:
        if a != b:
            step = next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
            mismatch.append(dict(request=rid, step=step, stock=a[step], tested=b[step]))
        if earlier is not None:
            stock, tested = earlier
            repeated["n"] += 1
            repeated["stock"] += stock != a
            repeated["tested"] += tested != b
            repeated["pair"] += a != b
            repeated["stable_stock_pair_changed"] += stock == a and a != b
    n = repeated["n"]
    return dict(
        requests=len(pairs),
        changed=len(mismatch),
        changed_fraction=len(mismatch) / len(pairs),
        median_first_step=median(d["step"] for d in mismatch) if mismatch else None,
        earliest=min(mismatch, key=lambda d: d["step"], default=None),
        repeat_subset=dict(
            requests=n,
            stock_changed=repeated["stock"],
            tested_changed=repeated["tested"],
            paired_changed=repeated["pair"],
            paired_changed_with_stable_stock=repeated["stable_stock_pair_changed"],
            stock_fraction=repeated["stock"] / n if n else None,
            tested_fraction=repeated["tested"] / n if n else None,
            paired_fraction=repeated["pair"] / n if n else None,
        ),
    )


def audit(root):
    session, gates = read(root / "session.json"), read(root / "gates.json")
    issues = []
    report = dict(
        session_status=session["status"],
        issues=issues,
        gates={},
        divergence={},
        incomplete_launches=[x for x in session["launched"] if x["state"] != "complete"],
        failed_rechecks=sorted(p.name for p in (root / "failures").glob("*.json")),
        interpretation=[
            "Reproduced means the recorded decision agrees with saved evidence, even for failures.",
            "Route units are live top-8 rows on sampled layers at aligned steps. Raw histograms "
            "check occupancy. Ordered identities are retained only in the summary.",
            "A route difference after output divergence may reflect different input tokens. "
            "Successful untraced C2 rechecks retain pass flags only.",
            "Changed means any token differs. Step indices start at zero. Each repeated request "
            "uses the earliest matched trial in its cell with identical prompt and output length.",
            "Live batching can change greedy outputs. These descriptive rates do not establish "
            "equivalence or isolate a cause.",
        ],
    )
    for arm, recorded in gates.items():
        try:
            detail = audit_gate(root, arm, recorded)
            if detail["reproduced"] is False:
                issues.append(f"Recorded gate disagrees with replay for {arm}")
            report["gates"][arm] = detail
        except BAD_INPUT as exc:
            issues.append(f"{arm} gate: {exc}")
            report["gates"][arm] = dict(passed=recorded["passed"], reproduced=None)
    if (root / "manifest.json").is_file():
        m = read(root / "manifest.json")
        if m["selection_hash"] != digest(session["selection"]):
            issues.append("Frozen selection hash mismatch")
        if session["primary"] not in m["arms"]:
            issues.append("Missing primary implementation")
        if m.get("scope") == "boundary":
            from .boundary import long_checks, manifest

            if digest(m) != digest(manifest(m["arms"], session["selection"])):
                issues.append("Different supplemental manifest")
            for arm, gate in gates.items():
                if not gate.get("cases"):
                    continue
                check = long_checks(root, arm)
                if read(root / f"locked_{arm}.json") != check:
                    issues.append(f"Mismatched extended check for {arm}")
                if arm in m["arms"] and not check["passed"]:
                    issues.append(f"Timed arm {arm} failed extended check")
                report["gates"][arm]["locked"] = check["passed"]
        coverage, verified = audit_trials(root, m, issues)
        report["trials"] = coverage
        for arm in m["arms"]:
            gate = report["gates"].get(arm, {})
            ok = gate.get("passed")
            if m.get("scope") == "controlled":
                from .matched import validation

                result = validation(root, arm)
                flags = {ref: val["passed"] for ref, val in result.items()}
                if result != read(root / f"validation_{arm}.json"):
                    issues.append(f"Changed validation for {arm}")
                if flags != session["accuracy"][arm]:
                    issues.append(f"Changed control decision for {arm}")
                gate["agreement"] = flags
                ok = flags["stock" if arm == "stock" else "tuned"]
            if not (ok and gate.get("reproduced")):
                issues.append(f"Timed arm {arm} lacks a verified passing gate")
            if arm == "stock":
                continue
            groups = defaultdict(list)
            try:
                for cell, rid, pair, earlier in paired_outputs(m, verified, arm):
                    for key in ("all", cell):
                        groups[key].append((rid, pair, earlier))
            except BAD_INPUT as exc:
                issues.append(f"{arm} outputs: {exc}")
                continue
            report["divergence"][arm] = {k: summarize(v) for k, v in groups.items()}
    report["complete"] = (
        not issues
        and session["status"] == "complete"
        and "trials" in report
        and not report["trials"]["missing"]
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    root = p.parse_args().root
    result = audit(root)
    write(root / "audit.json", result)
    print("Complete verified study:", result["complete"], "issues:", result["issues"])
    for arm, groups in result["divergence"].items():
        if "all" in groups:
            print(arm, groups["all"])
    if not result["complete"]:
        raise SystemExit(1)
