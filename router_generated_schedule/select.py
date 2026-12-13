"""Freeze a complete candidate and a native comparator per T on paired training-only inputs."""

import argparse
import hashlib
import json
from math import exp, log
from pathlib import Path
from statistics import mean, median

import torch

from .arms import Arm, methods
from .data import HERE, fingerprint, load_weights, load_x
from .measure import graph, info, paired, reference, runfile, validate
from .packed import build_packed_invoke


def stress_eligible(tag, t, records):
    method = tag.split("/")[-1]
    if method in ("native", "A"):
        return True
    rows = [
        r
        for r in records
        if r["t"] == t
        and r["variant"] == method.removesuffix("_parallel")
        and r["parallel"] == method.endswith("_parallel")
    ]
    if not rows:
        raise ValueError(f"Missing router correctness tests for {tag} T={t}")
    return all(r["slots_mismatched"] == 0 and r["weights_close"] for r in rows)


@torch.inference_mode()
def select(args):
    frozen = json.loads(args.frozen.read_text())
    stress = json.loads(args.stress.read_text())
    weights = load_weights(args.snapshot)
    reader = build_packed_invoke() if 8 in args.sizes else None
    selections = {}
    with runfile(args.output, "router schedule head-to-head training selection") as archive:
        info(archive, args)
        archive["frozen_sha256"] = hashlib.sha256(args.frozen.read_bytes()).hexdigest()
        archive["producer_correctness_sha256"] = hashlib.sha256(
            args.stress.read_bytes()
        ).hexdigest()
        for t in args.sizes:
            configs = frozen["choices"][str(t)]
            tags = {"default/native": ("native", None)}
            tags.update({"tuned/" + m: (m, configs[m]) for m in methods(t) if m != "A"})
            scores = {tag: [] for tag in tags}
            passed = {tag: stress_eligible(tag, t, stress) for tag in tags}
            for group, kind in ((0, "prefill"), (1, "decode")):
                states = [load_x(kind, t, group, alternate=a) for a in (False, True)]
                x = states[0].clone()
                references = [reference(s, weights) for s in states]
                calls, checks = {}, {}
                for tag, (m, cfg) in tags.items():
                    x.copy_(states[0])
                    arm = Arm(x, *weights, m, cfg, reader)
                    g, out = graph(arm.full)
                    results = []
                    for state, truth in zip(states, references):
                        x.copy_(state)
                        results.append(validate(arm, truth, g, out))
                    passed[tag] &= all(r["passed"] for r in results)
                    checks[tag] = {"states": results, "cfg": arm.actual_cfg}
                    calls[tag] = g.replay
                x.copy_(states[0])
                timing = paired(calls, 77549 + 137 * group + t, n=args.rounds, warm=5)
                base = timing["samples_us"]["default/native"]["event"]
                for tag in calls:
                    samples = timing["samples_us"][tag]["event"]
                    scores[tag].append(median(a / b for a, b in zip(samples, base)))
                archive["rows"].append(
                    dict(
                        t=t,
                        group=group,
                        kind=kind,
                        arms=checks,
                        timing=timing,
                        x_sha256=[fingerprint(s) for s in states],
                    )
                )
                print("selection", t, group, flush=True)
                del calls, g, out, arm
            ranking = sorted(
                (
                    dict(
                        tag=k,
                        passed=passed[k],
                        group_latency_ratios=v,
                        score=exp(mean(log(x) for x in v)),
                    )
                    for k, v in scores.items()
                ),
                key=lambda d: (d["score"], d["tag"] != "default/native", d["tag"]),
            )
            native = next(
                (r["tag"] for r in ranking if r["tag"].endswith("/native") and r["passed"]), None
            )
            alternative = next(
                (r["tag"] for r in ranking if not r["tag"].endswith("/native") and r["passed"]),
                None,
            )
            selections[str(t)] = dict(native=native, candidate=alternative, ranking=ranking)
        archive["selected"] = selections
    data = {
        "rule": "minimum geometric mean of two group median paired graph-event latency ratios",
        "reference": "default/native",
        "frozen_sha256": archive["frozen_sha256"],
        "archive_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "producer_correctness_sha256": archive["producer_correctness_sha256"],
        "training_groups": [0, 1],
        "choices": selections,
    }
    with args.selection.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--frozen", type=Path, default=HERE / "frozen.json")
    p.add_argument("--stress", type=Path, default=HERE / "raw/producer_correctness.json")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--selection", type=Path, default=HERE / "selection.json")
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--sizes", nargs="+", type=int, default=[1, 2, 3, 4, 8], choices=[1, 2, 3, 4, 8])
    args = p.parse_args()
    if args.selection.exists() or args.output.exists():
        p.error("Choose fresh output paths")
    select(args)
