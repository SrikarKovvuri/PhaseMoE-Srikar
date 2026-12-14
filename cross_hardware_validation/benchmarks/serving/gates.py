"""Compare generated responses and aligned diagnostic route samples."""

from .common import read


def outputs(out, variant, tag):
    return read(out / "diagnostics" / variant / (tag + ".json.gz"))


def trace(out, variant, tag):
    return read(out / "trace" / variant / (tag + ".json"))


def compare(reference, other):
    """Record the first generated divergence and only compare scores on common prefixes."""
    if reference["request_digest"] != other["request_digest"]:
        raise ValueError("Mismatched check workload")
    diffs, first, generated = [], [], 0
    for a, b in zip(reference["requests"], other["requests"], strict=True):
        if a["id"] != b["id"] or a["error"] or b["error"]:
            raise ValueError("Inconsistent or failed numerical check")
        if a["input_tokens"] != b["input_tokens"]:
            raise ValueError("Tokenizer input mismatch")
        if len(a["tokens"]) != len(b["tokens"]) or len(a["tokens"]) != a["expected"]:
            raise ValueError("Output length mismatch")
        generated += len(a["tokens"])
        for i, (t, u) in enumerate(zip(a["tokens"], b["tokens"], strict=True)):
            p, q = a["logprobs"][i], b["logprobs"][i]
            if t != u:
                first.append(
                    dict(id=a["id"], step=i, stock=t, variant=u, stock_scores=p, variant_scores=q)
                )
                break
            diffs.append(abs(p[str(t)] - q[str(t)]))
    return dict(
        exact_tokens=not first,
        tokens=generated,
        first_differences=first,
        comparable_logprobs=len(diffs),
        max_abs_logprob=max(diffs, default=None),
    )


def routes(a, b):
    aa, bb = a.get("routes", []), b.get("routes", [])
    keys = ("step", "layer", "live", "executed", "phase")

    def shape(r):
        return [r.get(k) for k in keys]

    same = [shape(r) for r in aa] == [shape(r) for r in bb]
    if not same or not aa:
        return dict(comparable=0, same_trace=same, mismatches=None)
    changes = [shape(x) for x, y in zip(aa, bb, strict=True) if x["ids"] != y["ids"]]
    return dict(comparable=len(aa), same_trace=same, mismatches=len(changes), first=changes[:1])


def evaluate(out, variant):
    """Require an exact greedy gate. Retain numerical differences for the investigation."""
    cases = {}
    for c in (2,) if variant == "stock" else (1, 2, 4, 8):
        label = f"check_c{c}"
        alt = "repeat_c2" if variant == "stock" else label
        result = compare(outputs(out, "stock", label), outputs(out, variant, alt))
        result["routes"] = routes(trace(out, "stock", label), trace(out, variant, alt))
        cases[label] = result
    coverage = trace(out, variant, "decode_c2")
    status = read(out / "deployments" / f"diag_{variant}.json")["status"]
    requires = variant in ("phase", "minimal", "tuned")
    captured = {i for s in status for i in s.get("capture_layers", [])}
    eligible = not requires or (
        (variant == "tuned" or coverage["activated"] > 0) and len(captured) == 16
    )
    return dict(
        passed=all(r["exact_tokens"] for r in cases.values()) and eligible,
        coverage_ok=eligible,
        captured_layers=sorted(captured),
        cases=cases,
        activated=coverage["activated"],
    )
