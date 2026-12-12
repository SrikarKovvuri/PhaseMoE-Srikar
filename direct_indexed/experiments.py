"""Direct-indexed initialization, staged numerical checks, tile training, and T=1 ablations."""
# Use the historical kernel package resolved by the common runtime.
# ruff: noqa: E402

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "block_study"))
import block_runtime as base  # noqa: E402

# isort: split

import torch
from common import errors, independent_reference
from method import graph, init_call, paired, runfile
from phasemoe.triton_backend import KernelConfig, moe_triton
from workloads import describe, make_route

from direct_indexed.backend import prepare
from phasemoe.config import MoEConfig
from phasemoe.reference import ExpertWeights

STAGES = ("gate", "down", "combine")
ANCHORS = (1, 4, 8, 16, 32)
# N, K, warps, consecutive output columns on the fast grid axis.
TILES = (
    (64, 32, 4, False),
    (64, 64, 4, False),
    (128, 32, 4, False),
    (128, 64, 4, False),
    (128, 64, 8, False),
    (256, 32, 4, False),
    (64, 32, 4, True),
    (64, 64, 4, True),
    (128, 64, 4, True),
    (256, 32, 4, True),
)
COMBINE = (32, 64, 128, 256)


def candidate(tile):
    n, k, warps, columns_first = tile
    return {"n": n, "k": k, "warps": warps, "columns_first": columns_first}


def config(gate, down, combine):
    return {
        "gate": candidate(TILES[gate]),
        "down": candidate(TILES[down]),
        "combine_n": COMBINE[combine],
    }


def resource(fn):
    compiled = fn()
    ptx = compiled.asm["ptx"]
    return {
        "name": compiled.metadata.name,
        "registers": compiled.n_regs,
        "spills": compiled.n_spills,
        "shared_bytes": compiled.metadata.shared,
        "num_warps": compiled.metadata.num_warps,
        "num_stages": compiled.metadata.num_stages,
        "mma_bf16": any("mma.sync" in line and "bf16" in line for line in ptx.splitlines()),
    }


def checked(actual, grouped, exact, rounded):
    return {
        name: errors(actual, ref)
        for name, ref in (
            ("historical_grouped", grouped),
            ("fp32", exact),
            ("staged_bf16", rounded),
        )
    }


def numerical_checks(data, frozen=None):
    for full, counts in ((False, (1, 3, 8, 17, 32)), (True, (1, 8))):
        model = base.CONFIG if full else MoEConfig(37, 53, 64, 8)
        w = ExpertWeights.random(model, seed=1, dtype=torch.bfloat16, device="cuda")
        for t in counts:
            variants = (["D0", "D1", "D2"] if t == 1 else ["D0", "D1"]) + ["D3", "D4", "D5"]
            choices = pick_tuning(t, frozen) if frozen else config(2, 7, 2)
            r = make_route(model, t, "balanced", 0).to("cuda")
            x = torch.empty((t, model.hidden_size), device="cuda", dtype=torch.bfloat16)
            x.zero_()
            plans = {
                v: prepare(
                    x, w, r, KernelConfig(), v, tuning=choices if v == "D5" else None, guards=True
                )
                for v in variants
            }
            replay = {v: graph(p.run) for v, p in plans.items()}
            for seed, kind, scale in (
                (7, "active_8", 0.25),
                (11, "uniform", 1),
                (11, "uniform", 4),
                (4, "balanced", 1),
            ):
                # The first route uses experts 0 and 63, and leaves the middle experts empty.
                source = make_route(model, t, kind, seed)
                if kind == "active_8":
                    source.expert_ids[source.expert_ids == 7] = 63
                r.expert_ids.copy_(source.expert_ids)
                r.weights.copy_(source.weights)
                x.copy_(
                    scale * torch.randn(x.shape, generator=torch.Generator().manual_seed(seed + 2))
                )
                hist = moe_triton(x, w, r, strategy="grouped")
                exact = independent_reference(x, w, r)
                rounded = independent_reference(x, w, r, rounded=True)
                baseline_fp32 = errors(hist, exact)
                baseline_staged = errors(hist, rounded)
                for v in variants:
                    plan = plans[v]
                    plan.hidden.fill_(float("nan"))
                    plan.proj.fill_(float("nan"))
                    plan.out.fill_(float("nan"))
                    replay[v]()
                    metrics = checked(plan.out, hist, exact, rounded)
                    replay_output = plan.out.clone()
                    plan.run()
                    row = {
                        "tokens": t,
                        "shape": [model.hidden_size, model.intermediate_size],
                        "seed": seed,
                        "distribution": kind,
                        "input_scale": scale,
                        "variant": v,
                        "metrics": metrics,
                        "original_fp32": baseline_fp32,
                        "original_staged": baseline_staged,
                        "bitwise_vs_grouped": torch.equal(plan.out, hist),
                        "eager_graph_bitwise_equal": torch.equal(plan.out, replay_output),
                        "guard_rows": plan.guards_ok(),
                        "all_stage_buffers_finite": all(
                            bool(a.isfinite().all()) for a in (plan.hidden, plan.proj, plan.out)
                        ),
                    }
                    data["rows"].append(row)
                    if not (
                        row["guard_rows"]
                        and row["eager_graph_bitwise_equal"]
                        and row["all_stage_buffers_finite"]
                        and metrics["historical_grouped"]["passed"]
                        and (
                            metrics["staged_bf16"]["passed"]
                            or (not baseline_staged["passed"] and row["bitwise_vs_grouped"])
                        )
                        and (
                            metrics["fp32"]["passed"]
                            or (scale == 4 and not baseline_fp32["passed"])
                        )
                    ):
                        raise RuntimeError(f"Numerical regression: {t} {v} {scale} {kind}: {row}")
            print(
                f"validated original-order and graph changes T={t}, shape={model.hidden_size}",
                flush=True,
            )


def pick_tuning(t, frozen):
    key = min((int(n) for n in frozen["selected"]), key=lambda n: abs(math.log2(t / n)))
    return frozen["selected"][str(key)]["tuning"]


def train(data, freeze_path):
    if freeze_path.exists():
        raise FileExistsError(freeze_path)
    w = base.weights()
    cfg = KernelConfig()
    observations = defaultdict(lambda: defaultdict(list))
    for seed in (101, 202):
        cases = [
            (t, kind) for t in ANCHORS for kind in ("random", "max") if t > 1 or kind == "random"
        ]
        random.Random(seed).shuffle(cases)
        for t, kind in cases:
            r = base.route_for(t, kind, seed).to("cuda")
            x = base.inputs(t, seed)
            plans = []
            buffers = None
            for idx in range(len(TILES)):
                plan = prepare(
                    x, w, r, cfg, "D5", tuning=config(idx, idx, idx % len(COMBINE)), buffers=buffers
                )
                buffers = (plan.hidden, plan.proj, plan.out)
                plans.append(plan)
            hist = moe_triton(x, w, r, strategy="grouped")
            exact = independent_reference(x, w, r)
            rounded = independent_reference(x, w, r, rounded=True)
            checks, resources, startup = [], [], []
            for plan in plans:
                startup.append(init_call(plan.run))
                check = checked(plan.out, hist, exact, rounded)
                if not all(c["passed"] for c in check.values()):
                    raise RuntimeError(f"Incorrect training candidate: {check}")
                checks.append(check)
                compiled = {stage: resource(getattr(plan, stage)) for stage in STAGES}
                if not all(compiled[stage]["mma_bf16"] for stage in ("gate", "down")):
                    raise RuntimeError(f"Direct projections lack BF16 MMA opcodes: {compiled}")
                resources.append(compiled)
            for _ in range(3):
                for p in plans:
                    p.run()
            marks = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            for event in marks:
                event.record()
            marks[-1].synchronize()
            rng = random.Random(seed * 1000 + t + (kind == "max"))
            times = {
                stage: [[] for _ in (COMBINE if stage == "combine" else TILES)] for stage in STAGES
            }
            orders = []
            for _ in range(10):
                gs = rng.sample(range(len(TILES)), len(TILES))
                ds = rng.sample(range(len(TILES)), len(TILES))
                cs = list(range(len(COMBINE))) * 2 + rng.sample(range(len(COMBINE)), 2)
                rng.shuffle(cs)
                order = list(zip(gs, ds, cs))
                orders.append(order)
                for g, d, c in order:
                    # Queue an entire prior block to keep the GPU busy as stage markers are submitted.
                    plans[0].run()
                    marks[0].record()
                    plans[g].gate()
                    marks[1].record()
                    plans[d].down()
                    marks[2].record()
                    plans[c].combine()
                    marks[3].record()
                    marks[-1].synchronize()
                    for i, (stage, selected) in enumerate(zip(STAGES, (g, d, c))):
                        times[stage][selected].append(marks[i].elapsed_time(marks[i + 1]) * 1000)
            for stage, samples in times.items():
                medians = list(map(median, samples))
                if min(medians) <= 0:
                    raise RuntimeError("Sub-resolution training interval")
                observations[t][stage].append([x / min(medians) for x in medians])
            data["rows"].append(
                {
                    "tokens": t,
                    "kind": kind,
                    "seed": seed,
                    "occupancy": describe(r),
                    "times_us": times,
                    "orders": orders,
                    "correctness": checks,
                    "first_invocation_us": startup,
                    "resources": resources,
                }
            )
            print(f"direct training T={t} {kind} seed={seed}", flush=True)
    frozen = {
        "projection_candidates": TILES,
        "combine_widths": COMBINE,
        "train_seeds": [101, 202],
        "selected": {},
    }
    for t, stages in sorted(observations.items()):
        scores = {
            stage: [median(values) for values in zip(*trials)] for stage, trials in stages.items()
        }
        choices = [min(range(len(scores[s])), key=scores[s].__getitem__) for s in STAGES]
        frozen["selected"][str(t)] = {"tuning": config(*choices), "normalized_scores": scores}
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    with freeze_path.open("x") as f:
        json.dump(frozen, f, indent=2)
        f.write("\n")


def ablate(data, frozen):
    w = base.weights()
    for seed in (0, 11, 22):
        x = base.inputs(1, seed)
        r = base.route_for(1, "random", seed).to("cuda")
        cfg = KernelConfig()
        plans = {
            v: prepare(x, w, r, cfg, v, tuning=pick_tuning(1, frozen) if v == "D5" else None)
            for v in ("D0", "D1", "D2", "D3", "D4", "D5")
        }
        exact = independent_reference(x, w, r)
        rounded = independent_reference(x, w, r, rounded=True)
        historical = moe_triton(x, w, r, strategy="grouped")
        checks = {v: checked(p.run(), historical, exact, rounded) for v, p in plans.items()}
        if not all(c["passed"] for metrics in checks.values() for c in metrics.values()):
            raise RuntimeError(f"Incorrect ablation: {checks}")
        methods = {v: p.run for v, p in plans.items()}
        replays = {v: graph(fn) for v, fn in methods.items()}
        timing = {
            mode: paired(fns, seed, n=96, warm=12)
            for mode, fns in (("eager", methods), ("graph", replays))
        }
        stage_timing = {}
        for stage in STAGES:
            methods = {v: getattr(p, stage) for v, p in plans.items()}
            stage_timing[stage] = paired(
                {v: graph(fn) for v, fn in methods.items()}, seed, n=48, warm=8
            )
        data["rows"].append(
            {
                "tokens": 1,
                "seed": seed,
                "timing": timing,
                "stage_graph": stage_timing,
                "checks": checks,
                "row_grids": {v: p.capacity for v, p in plans.items()},
                "workspace_bytes": {v: p.workspace_bytes for v, p in plans.items()},
            }
        )
        print(f"direct ablations seed={seed}", flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "verify", "ablate"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frozen", type=Path)
    args = p.parse_args()
    if args.mode != "verify" and args.frozen is None:
        p.error("--frozen is required")
    with runfile(args.output, "direct_indexed_" + args.mode) as data:
        if args.mode == "train":
            train(data, args.frozen)
        else:
            frozen = json.loads(args.frozen.read_text()) if args.frozen else None
            if args.mode == "verify":
                numerical_checks(data, frozen)
            else:
                ablate(data, frozen)


if __name__ == "__main__":
    main()
