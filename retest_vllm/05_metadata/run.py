"""Compare native/specialized metadata, grid extent and joined two-stream FC2 execution."""

import argparse
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import torch

from retest_vllm import common
from router_generated_schedule import native
from router_generated_schedule.arms import Arm
from router_generated_schedule.measure import errors, graph, reference, runfile
from router_generated_schedule.model_compare import observe
from router_generated_schedule.packed import build_packed_invoke
from router_generated_schedule.producers import write_schedule
from router_generated_schedule.schedule_oracle import check_grouped

from .ops import Hook, intermediate, routed, stage

HERE = Path(__file__).resolve().parent
MODES = ["stock", "serial", "parallel"]
ROUTING = ["native", "fused"]
CANDIDATES = [(32, 64), (64, 64), (128, 32)]


def file_digests():
    paths = [HERE / "run.py", HERE / "ops.py", HERE.parent / "common.py"]
    return {
        str(p.relative_to(HERE.parent)): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for p in paths
    }


def config(n, k):
    return dict(
        native.get_config(8),
        GROUP_SIZE_M=1,
        BLOCK_SIZE_M=16,
        BLOCK_SIZE_N=n,
        BLOCK_SIZE_K=k,
        num_warps=4,
        num_stages=2,
    )


def training(out, snapshot):
    weights = common.load_weights(snapshot)
    scores = {}
    with runfile(out, "Overlap and metadata equal-budget development") as raw:
        raw["experiment_sources"] = file_digests()
        raw["configs"] = [config(n, k) for n, k in CANDIDATES]
        for group, kind in [(0, "decode"), (1, "prefill")]:
            x = common.load_real(kind, 8, group)
            for router, mode in [(r, m) for r in ROUTING for m in MODES] + [("special", "stock")]:
                tag = router + "/" + mode
                fns = {
                    str(i): routed(x, weights, cfg, router, Hook(mode))
                    for i, cfg in enumerate(raw["configs"])
                }
                timing = common.measure(fns, 1208 + group, 9, 2)
                values = [
                    median(timing["samples_us"][f"{i}/graph"]["event"]) for i in range(len(fns))
                ]
                scores.setdefault(tag, []).append([v / min(values) for v in values])
                raw["rows"].append(dict(kind=kind, group=group, tag=tag, timing=timing))
        raw["choices"] = {
            tag: raw["configs"][
                min(range(len(CANDIDATES)), key=lambda i: mean(s[i] for s in values))
            ]
            for tag, values in scores.items()
        }
    return raw["choices"]


def check_permutation(ids, p, cfg):
    general = native.prepare_assignment(ids, cfg, grouped=True)
    specialized = native.allocate_assignment(ids, cfg)
    for v in specialized:
        v.fill_(-987)
    write_schedule(ids, *specialized, bm=cfg["BLOCK_SIZE_M"])
    for desc in (specialized, general):
        check_grouped(ids.cpu().numpy(), *(a.cpu().numpy() for a in desc), cfg["BLOCK_SIZE_M"])
    return dict(
        count_equal=int(general[2].item()) == int(specialized[2].item()),
        weights_finite=bool(p.isfinite().all()),
    )


def stage_tests(x, weights, cfg, truth, seed, rounds):
    _, p, ids, _, _ = truth
    desc = native.prepare_assignment(ids, cfg)
    tiles = desc[2].item() // cfg["BLOCK_SIZE_M"]
    act = intermediate(x, weights, p, desc, cfg)
    ops, checks = {}, {}
    for mode in ["stock", "serial", "parallel", "oracle_grid"]:
        arm, dst = stage(x, weights, p, desc, cfg, act, Hook(mode, tiles))
        dst.fill_(float("nan"))
        out = arm().clone()
        if mode == "stock":
            expected = out
        g, saved = graph(arm)
        dst.fill_(float("nan"))
        g.replay()
        checks[mode] = bool(torch.equal(out, expected) and torch.equal(saved, expected))
        ops[mode] = arm

    def special():
        d = native.allocate_assignment(ids, cfg)
        write_schedule(ids, *d, bm=cfg["BLOCK_SIZE_M"])
        return d

    ops.update(native_builder=lambda: native.prepare_assignment(ids, cfg), special_builder=special)
    report = dict(
        timing=common.measure(ops, seed, rounds, 3),
        checks=checks,
        assignment=check_permutation(ids, p, cfg),
        tiles=tiles,
        allocated_tiles=desc[1].numel(),
    )
    return report


def stage16(weights, group, rounds):
    # Two disjoint groups from the same capture. The second starts in held-out group 2..6.
    a = common.load_real("decode", 8, group, 0, 1)
    b = common.load_real("decode", 8, 2 + (group - 1) % 5, 0, 1)
    states = [torch.cat((a, b)), torch.cat((b, a))]
    x = states[0].clone()
    # Other widths can be tested separately; this control changes only the shape-bound EM.
    cfg = config(64, 64)
    native_fn = routed(x, weights, cfg, "native", Hook())
    bounded = routed(x, weights, cfg, "native", Hook("bounded"))
    refs = [reference(state, weights) for state in states]
    r = refs[0]
    out = bounded()
    fns = {"native": native_fn, "bounded": bounded}
    checks = {}
    for label, fn in fns.items():
        g, saved = graph(fn)
        checks[label] = []
        for state, truth in zip(states, refs):
            x.copy_(state)
            saved.fill_(float("nan"))
            g.replay()
            checks[label].append(
                dict(
                    reference=errors(saved, truth[3]),
                    native=errors(saved, truth[4]),
                    replay_bitwise=torch.equal(saved, fn()),
                )
            )
        x.copy_(states[0])
    row = dict(
        t=16,
        kind="new_decode_16",
        layer=0,
        group=group,
        same=torch.equal(out, native_fn()),
        fp32=errors(out, r[3]),
        checks=checks,
        live_tiles=int(r[2].unique().numel()),
        capacity_tiles=68,
        shape_bound_tiles=64,
        cfg=cfg,
        timing=common.measure(fns, 9812 + group, rounds, 3),
    )
    if group == 2:
        from profile_guarded import capture

        row["trace"] = capture({f"T16/{k}": graph(fn)[0].replay for k, fn in fns.items()})
    return row


def case(weights, snapshot, kinds, layer, group, step, choices, reader, rounds):
    kind = kinds
    states = [common.load_real(kind, 8, group, layer, step, alternate=i) for i in (False, True)]
    x = states[0].clone()
    gold = [reference(s, weights) for s in states]
    active = int(gold[0][2].unique().numel())
    hist = Counter(Counter(gold[0][2].flatten().tolist()).values())
    fixed = common.freeze("frozen")["8"]["native"]
    fns = common.production_controls(x, weights, snapshot)
    fns["packed"] = Arm(
        x, *weights, "P1_parallel", common.freeze("frozen")["8"]["P1_parallel"], reader
    ).full
    route_checks = {}
    from router_generated_schedule.measure import validate

    for rt, method in (("native", "native"), ("fused", "D"), ("packed", "P1_parallel")):
        arm = Arm(x, *weights, method, fixed, reader)
        g, out = graph(arm.full)
        route_checks[rt] = []
        for s, t in zip(states, gold):
            x.copy_(s)
            route_checks[rt].append(validate(arm, t, g, out))
        x.copy_(states[0])
    # Equal config and allocation policy across 2x2 comparisons; tuned rows remain separate.
    tags = [(r, m) for r in ROUTING for m in MODES] + [("special", "stock")]
    aliases = {}
    for rt, mode in tags:
        tag = rt + "/" + mode
        fns["fixed/" + tag] = routed(x, weights, fixed, rt, Hook(mode))
        if fixed == choices[tag]:
            aliases["tuned/" + tag] = "fixed/" + tag
        else:
            fns["tuned/" + tag] = routed(x, weights, choices[tag], rt, Hook(mode))
    # This upper bound is computed with both routes for safe changed-state checks. It is free
    # knowledge of the route and is excluded from comparisons to production.
    oracle_bound = max(int(t[2].unique().numel()) for t in gold)
    for rt in ROUTING:
        fns["diagnostic/" + rt + "/oracle_grid"] = routed(
            x, weights, fixed, rt, Hook("oracle_grid", oracle_bound)
        )
    checks = {}
    for key, fn in fns.items():
        _, checks[key] = observe(fn, states, gold, x)
    result = dict(
        kind=kind,
        t=8,
        group=group,
        layer=layer,
        step=step,
        active=active,
        hist=dict(hist),
        fixed=fixed,
        aliases=aliases,
        oracle_bound=oracle_bound,
        checks=checks,
        route=route_checks,
        stage=stage_tests(x, weights, fixed, gold[0], 9022 + group, rounds),
        timing=common.measure(fns, 8530 + group, rounds, 3),
    )
    if kind == "old_mixed_decode" and group == 2:
        from profile_guarded import capture

        tags = [
            "fixed/native/stock",
            "fixed/special/stock",
            "fixed/fused/stock",
            "fixed/fused/serial",
            "fixed/fused/parallel",
            "diagnostic/fused/oracle_grid",
        ]
        result["trace"] = capture({k: graph(fns[k])[0].replay for k in tags})
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "confirm", "smoke"))
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "raw")
    p.add_argument("--rounds", type=int, default=50)
    a = p.parse_args()
    freeze = a.out / "frozen.json"
    if a.mode == "train":
        if freeze.exists():
            raise FileExistsError(freeze)
        path = a.out / "train.json.gz"
        choices = training(path, a.snapshot)
        freeze.write_text(
            json.dumps(
                dict(choices=choices, train_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                indent=2,
            )
            + "\n"
        )
        return
    choices = (
        json.loads(freeze.read_text())["choices"]
        if a.mode == "confirm"
        else {r + "/" + m: config(64, 64) for r in ROUTING + ["special"] for m in MODES}
    )
    reader = build_packed_invoke()
    with runfile(a.out / (a.mode + ".json.gz"), "Metadata grid and stream comparison") as d:
        d["experiment_sources"] = file_digests()
        if freeze.exists():
            d["frozen_sha256"] = hashlib.sha256(freeze.read_bytes()).hexdigest()
        d["pin"] = native.provenance()
        for layer in [0, 8, 15] if a.mode == "confirm" else [0]:
            w = common.load_weights(a.snapshot, layer)
            kinds = ["decode", "prefill"] + (
                ["old_decode", "old_mixed_decode", "old_prefill"] if layer == 0 else []
            )
            for kind in kinds if a.mode == "confirm" else ["old_mixed_decode"]:
                for group in range(2, 7) if a.mode == "confirm" else [2]:
                    step = 1 + (group - 2) % 4
                    row = case(w, a.snapshot, kind, layer, group, step, choices, reader, a.rounds)
                    d["rows"].append(row)
                    print(kind, layer, group, row["active"], flush=True)
                    gc.collect()
            if layer == 0 and a.mode == "confirm":
                d["shape_bound"] = [stage16(w, g, a.rounds) for g in range(2, 7)]


if __name__ == "__main__":
    main()
