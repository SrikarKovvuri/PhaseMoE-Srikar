"""Inspect first greedy mismatches on equal prefixes and matched pair schedules only."""

from pathlib import Path

from cross_hardware_validation.benchmarks.kernel.reduce import save
from cross_hardware_validation.benchmarks.serving.audit import route_changes, validate_trial
from cross_hardware_validation.benchmarks.serving.boundary import locked
from cross_hardware_validation.benchmarks.serving.common import read
from cross_hardware_validation.benchmarks.serving.gates import outputs, trace

ROOT = Path(__file__).resolve().parents[1] / "results"


def margin(scores, selected):
    """Chosen score minus the strongest reported alternative, in natural-log units."""
    if len(scores) < 2:
        return None
    return scores[str(selected)] - max(v for k, v in scores.items() if k != str(selected))


def mismatch(a, b):
    # Stop before the two autoregressive histories diverge.
    assert len(a["tokens"]) == len(b["tokens"])
    index = next(
        (i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y),
        None,
    )
    stop = len(a["tokens"]) if index is None else index
    diffs = [
        abs(a["logprobs"][i][str(t)] - b["logprobs"][i][str(t)])
        for i, t in enumerate(a["tokens"][:stop])
    ]
    result = dict(
        request=a["id"],
        identical=index is None,
        matching_prefix=stop,
        max_abs_logprob_delta=max(diffs, default=None),
        first_token_1based=None,
        stock_token=None,
        variant_token=None,
        stock_gap=None,
        variant_gap=None,
    )
    if index is not None:
        x, y = (r["tokens"][index] for r in (a, b))
        result.update(
            first_token_1based=index + 1,
            stock_token=x,
            variant_token=y,
            stock_gap=margin(a["logprobs"][index], x),
            variant_gap=margin(b["logprobs"][index], y),
        )
    return result


def inspect(folder, arm, reference="stock"):
    for i, task in enumerate(locked()):
        a = f"locked_{i}"
        b = f"repeated_{i}" if arm == reference else a
        raw = outputs(folder, reference, a), outputs(folder, arm, b)
        validate_trial(raw[0], reference, task)
        validate_trial(raw[1], arm, task)
        info = dict(gpu=folder.parent.name, baseline=reference, arm=arm, pair=i)
        results = [mismatch(x, y) for x, y in zip(*(t["requests"] for t in raw), strict=True)]
        cutoff = min(r["matching_prefix"] for r in results)
        # Step zero is prefill. The first differing token was sampled *after* its
        # forward pass, so the routes that produced that token are still comparable.
        traces = trace(folder, reference, a), trace(folder, arm, b)
        samples = [[x for x in d["routes"] if x["step"] <= cutoff] for d in traces]
        changes = route_changes(*samples)
        yield [dict(**info, **r) for r in results], dict(
            **info,
            last_comparable_step=min(cutoff, 127),
            same_trace=changes["aligned"],
            rows=changes.get("comparable_rows", 0),
            exact=changes.get("exact"),
            order_only=changes.get("order_only"),
            membership=changes.get("membership"),
        )


def main():
    out = ROOT / "comparison"
    out.mkdir(exist_ok=True)
    tokens, routes = [], []
    for device in ("l40s", "h100"):
        folder = ROOT / device / "boundary"
        for file in sorted(folder.glob("locked_*.json")):
            arm = file.stem.removeprefix("locked_")
            detail = []
            for rows, sampled in inspect(folder, arm):
                detail.extend(rows)
                routes.append(sampled)
            assert all(r["identical"] for r in detail) == read(file)["passed"]
            tokens.extend(detail)
        main_study = ROOT / device / "serving"
        for file in sorted(main_study.glob("validation_*.json")):
            arm = file.stem.removeprefix("validation_")
            for ref, result in read(file).items():
                detail = []
                for rows, sampled in inspect(main_study, arm, ref):
                    detail.extend(rows)
                    routes.append(sampled)
                assert all(r["identical"] for r in detail) == result["extended"]["passed"]
                tokens.extend(detail)
    save(out / "locked_tokens.csv", tokens)
    save(out / "locked_routes.csv", routes)


if __name__ == "__main__":
    main()
