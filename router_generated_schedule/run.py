"""Evaluate live routed blocks in interleaved paired rounds."""

import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

import torch

from .arms import Arm, methods
from .data import HERE, fingerprint, load_weights, load_x
from .measure import graph, info, paired, reference, runfile, validate
from .packed import build_packed_invoke
from .train import train

SIZES = (1, 2, 3, 4, 8)


def arm_specs(t, frozen):
    baseline = frozen["native"]
    specs = {"default/native": ("native", None), "default/A": ("A", None)}
    for m in methods(t, diagnostics=True):
        specs["matched/" + m] = m, baseline
    for m in methods(t):
        specs["tuned/" + m] = m, frozen[m]
    return specs


def bind_case(t, kind, group, weights, reader, table):
    initial = load_x(kind, t, group)
    x = initial.clone()
    states = [initial, load_x(kind, t, group, alternate=True)]
    truths = [reference(state, weights) for state in states]
    samples, checks, aliases, cache = {}, {}, {}, {}
    for tag, (m, cfg) in arm_specs(t, table).items():
        key = m, json.dumps(cfg, sort_keys=True)
        if key in cache:
            aliases[tag] = cache[key]
            continue
        cache[key] = tag
        x.copy_(initial)
        arm = Arm(x, *weights, m, cfg, reader)
        fullgraph, out = graph(arm.full)
        verify = []
        for state, truth in zip(states[:1] if arm.free else states, truths):
            x.copy_(state)
            verify.append(validate(arm, truth, fullgraph, out))
        x.copy_(initial)
        checks[tag] = dict(cfg=arm.actual_cfg, states=verify)
        samples[tag + "/full/eager"] = arm.full
        samples[tag + "/full/graph"] = fullgraph.replay
        if not arm.free and tag.startswith("matched/"):
            pgraph, _ = graph(arm.producer)
            samples[tag + "/producer/eager"] = arm.producer
            samples[tag + "/producer/graph"] = pgraph.replay
    return samples, dict(
        t=t,
        live_t=t,
        executed_t=t,
        group=group,
        kind=kind,
        aliases=aliases,
        x_sha256=[fingerprint(s) for s in states],
        arms=checks,
    )


def evaluate(args, weights, reader):
    frozen = json.loads(args.frozen.read_text())
    with runfile(args.output, "router schedule " + args.mode) as data:
        info(data, args)
        data["frozen_sha256"] = hashlib.sha256(args.frozen.read_bytes()).hexdigest()
        selected = json.loads(args.selection.read_text())
        if selected["frozen_sha256"] != data["frozen_sha256"]:
            raise ValueError("Training selection refers to a different configuration freeze")
        data["selection_sha256"] = hashlib.sha256(args.selection.read_bytes()).hexdigest()
        for group in args.groups:
            cases = [
                (t, kind)
                for t in args.sizes
                for kind in args.kinds
                if kind != "prior_decode" or t == 1
            ]
            random.Random(994 + group).shuffle(cases)
            for t, kind in cases:
                samples, row = bind_case(t, kind, group, weights, reader, frozen["choices"][str(t)])
                if args.mode == "profile":
                    from profile_guarded import capture

                    targets = {k: v for k, v in samples.items() if k.endswith("/full/graph")}
                    row["trace"] = capture(targets)
                else:
                    row["timing"] = paired(samples, 779 + 318 * group + t, n=args.rounds, warm=5)
                data["rows"].append(row)
                print(args.mode, group, t, kind, len(samples), flush=True)
                del samples
                gc.collect()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "confirm", "profile"))
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--frozen", type=Path, default=HERE / "frozen.json")
    p.add_argument("--selection", type=Path, default=HERE / "selection.json")
    p.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    p.add_argument(
        "--kinds",
        nargs="+",
        default=["decode", "prefill"],
        choices=["decode", "prefill", "synthetic", "prior_decode", "mixed_decode"],
    )
    p.add_argument("--groups", nargs="+", type=int, choices=range(2, 7), default=list(range(2, 7)))
    p.add_argument("--rounds", type=int)
    args = p.parse_args()
    if args.output.exists() or (args.mode == "train" and args.frozen.exists()):
        p.error("Supply fresh output paths")
    args.rounds = args.rounds or (11 if args.mode == "train" else 50)
    weights = load_weights(args.snapshot)
    reader = build_packed_invoke() if 8 in args.sizes else None
    if args.mode == "train":
        train(args, weights, reader)
    else:
        evaluate(args, weights, reader)


if __name__ == "__main__":
    main()
