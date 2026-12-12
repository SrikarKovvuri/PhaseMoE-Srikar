"""Compare frozen full-block strategies on changing device inputs and held-out routes."""

import argparse
import random
from functools import partial
from pathlib import Path

import torch
from baselines import cfg_for, set_input
from block_runtime import ROOT, Block, inputs, route_for, weights
from common import errors, independent_reference
from method import graph, init_call, load, paired, runfile
from phasemoe.triton_backend import moe_triton
from workloads import describe, fingerprint, real_routes

from direct_indexed.backend import prepare as direct
from direct_indexed.experiments import pick_tuning
from metadata_fusion.fused import prepare as fused
from phasemoe.routing import Routing

SIZES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048)


def cases(training):
    grid = [
        (t, k)
        for t in SIZES
        for k in (
            ("max", "random")
            if training
            else (
                ("max", "min", "random", "skewed") if t <= 32 else ("random", "balanced", "skewed")
            )
        )
    ]
    if not training:
        grid.extend((r.num_tokens, n) for n, r, _ in real_routes())
        grid.extend((8, "prefix:" + n) for n, _, _ in real_routes())
    return grid


def cpu_route(t, name, seed, decoded=None):
    if name.startswith("decode:"):
        return decoded[name]
    if name.startswith("prefix:"):
        whole = route_for(t, name[7:], seed)
        return Routing(whole.expert_ids[:t], whole.weights[:t], 64)
    r = route_for(t, name, seed)
    if name in ("min", "max", "balanced"):
        ids = torch.randperm(64, generator=torch.Generator().manual_seed(seed + 1200))[r.expert_ids]
        return Routing(ids, r.weights, 64)
    return r


def plans(x, w, r, cfg, dtune, include_direct):
    b = Block(x, w, r, cfg)
    f = Block(x, w, r, cfg, metadata=fused(r.expert_ids, cfg.block_m))
    methods = {"B": b, "F": f}
    if include_direct:
        methods["D"] = direct(x, w, r, cfg, "D5", tuning=pick_tuning(r.num_tokens, dtune))
    return methods


def numerical(plan, ref, rounded, math_ref):
    v = plan.out
    return {
        "original": errors(v, ref),
        "staged": errors(v, rounded),
        "math": errors(v, math_ref),
        "bitwise_original": torch.equal(v, ref),
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "confirm"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--policy", type=Path)
    p.add_argument(
        "--cases", type=Path, help="JSON list of [T, route family] pairs for independent follow-up"
    )
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--rounds", type=int)
    p.add_argument(
        "--decode",
        type=Path,
        help="Replay first and last layers of every recorded greedy decode step",
    )
    args = p.parse_args()
    training = args.mode == "train"
    bt = load(ROOT / "block_study/raw/tune.json.gz")
    dt = load(ROOT / "direct_indexed/frozen.json")
    policy = load(args.policy) if args.policy else None
    decoded = {}
    if args.decode:
        capture = load(args.decode)
        if training or args.cases or capture["num_experts"] != 64 or capture["top_k"] != 8:
            p.error(
                "Actual decode replay uses a dedicated confirmation run with OLMoE top-8 routes"
            )
        for step in capture["rows"]:
            for layer in (step["layers"][0], step["layers"][-1]):
                key = f"decode:step{step['decode_step']}:layer{layer['layer']}"
                decoded[key] = Routing(
                    torch.tensor(layer["expert_ids"]), torch.tensor(layer["weights"]), 64
                ).validate()
        if not decoded:
            p.error("The decode capture contains no steps")
    with runfile(args.output, "full-block " + args.mode) as d:
        w = weights()
        d["policy"] = policy
        d["choices"] = {"direct": dt, "fused": load(ROOT / "metadata_fusion/frozen.json")}
        for seed in args.seeds or ((101, 202, 303) if training else (0, 11, 22)):
            grid = (
                [(r.num_tokens, k) for k, r in decoded.items()]
                if decoded
                else (load(args.cases) if args.cases else cases(training))
            )
            random.Random(seed).shuffle(grid)
            for t, name in grid:
                cfg = cfg_for(bt, t)
                cpus = [cpu_route(t, name, k, decoded) for k in (seed, seed + 97)]
                rs = [c.to("cuda") for c in cpus]
                xs = [inputs(t, k) for k in (seed, seed + 97)]
                r = cpus[0].to("cuda")
                x = xs[0].clone()
                methods = plans(x, w, r, cfg, dt, t <= 32 or "/" in name)
                funcs = {}
                first = {}
                checks = {}
                for k, b in methods.items():
                    first[k] = init_call(b.run)
                    funcs[k] = b.run
                    funcs["graph_" + k] = graph(b.run)
                if not training:
                    funcs["B0"] = partial(moe_triton, x, w, r, strategy="grouped")
                    first["B0"] = init_call(funcs["B0"])

                def change(j):
                    set_input(x, r, xs, rs, j % 2)

                for j in (0, 1):
                    change(j)
                    original = moe_triton(x, w, r, strategy="grouped")
                    rounded = independent_reference(x, w, r, rounded=True)
                    math_ref = independent_reference(x, w, r)
                    checks[str(j)] = {}
                    for k, b in methods.items():
                        funcs["graph_" + k]()
                        result = numerical(b, original, rounded, math_ref)
                        if not result["original"]["passed"] or not result["staged"]["passed"]:
                            raise RuntimeError((name, t, seed, k, result))
                        checks[str(j)][k] = result
                    if not torch.equal(methods["B"].out, methods["F"].out):
                        raise RuntimeError(
                            ("F changed the identically tiled grouped output", t, name, seed, j)
                        )
                if policy:
                    from adaptive_execution.policy import choose

                    for prefix, mode in (("", "eager"), ("graph_", "graph")):

                        def dispatch(pre=prefix, rule=policy[mode]["rule"]):
                            return funcs[pre + choose(t, rule)]()

                        funcs[prefix + "P"] = dispatch
                fixed = "/" in name or name.startswith("decode:")
                change(0)
                default_rounds = (12 if training else 24) if t <= 128 else (5 if training else 10)
                timing = paired(
                    funcs,
                    seed + t,
                    n=args.rounds or default_rounds,
                    warm=4,
                    before=None if fixed else change,
                )
                d["rows"].append(
                    dict(
                        seed=seed,
                        t=t,
                        kind=name,
                        routing="fixed trace" if fixed else "alternating",
                        route_sha=[fingerprint(c) for c in cpus],
                        occupancy=[describe(c) for c in cpus],
                        cfg=cfg.__dict__,
                        first_call_us=first,
                        timing=timing,
                        checks=checks,
                        direct_logical_down_weight_visits=t * 8,
                        total_unique_weight_bytes=describe(cpus[0])["active_experts"] * 12 * 2**20,
                    )
                )
            print("complete", args.mode, seed, len(grid), flush=True)


if __name__ == "__main__":
    main()
