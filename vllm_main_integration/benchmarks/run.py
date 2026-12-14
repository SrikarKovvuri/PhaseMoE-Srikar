"""Paired production OLMoE factory experiments, launched from the repository root."""

import argparse
import hashlib
import json
import os
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median

import torch
from safetensors import safe_open

from retest_vllm.common import load_real, load_weights
from router_generated_schedule.data import fp32_oracle
from router_generated_schedule.measure import runfile
from router_generated_schedule.schedule_oracle import check_grouped

from .factory import ModelBlock
from .timing import Timed, gate, paired
from .variants import CUSTOM, Arm, choices, custom_routes

HERE = Path(__file__).resolve().parents[1]
PIN = "349acd674"
CANDIDATES = ["A", "B", "C", "D", "C_parallel", "D_parallel", "E", "F", "G", "G_native"]
SHAPES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 32, 64, 128]


def read_inputs(path, kind, t, group, layer, step, alternate=False):
    if kind.startswith("old_") or kind.startswith("prior_"):
        return load_real(kind.removeprefix("prior_"), t, group, layer, step, alternate)
    with safe_open(path, framework="pt", device="cpu") as f:
        base = 8 * group
        if kind == "decode":
            if t > 8:
                raise ValueError("Decode groups contain eight independent requests")
            x = f.get_slice(f"l{layer}_s{step}")[base : base + 8, 0]
            x = x.roll(int(alternate), dims=0)[:t]
        else:
            all_states = f.get_slice(f"l{layer}_s0")[base : base + 8]
            if t <= all_states.shape[1]:
                x = all_states[int(alternate), -t:]
            else:
                available = all_states.roll(int(alternate), dims=0).flatten(0, 1)
                if len(available) < t:
                    raise ValueError("Insufficient prefill rows")
                x = available[:t]
    return x.contiguous().cuda()


def model_for(args, layer):
    w = load_weights(args.snapshot, layer)
    model = ModelBlock(*w, snapshot=args.snapshot)
    model.weights = w
    info = model.describe()
    if "triton_moe.TritonExperts" not in info["compute"]:
        raise RuntimeError(f"Unsupported native backend for these paired interventions: {info}")
    return model


def train(a, data):
    model = model_for(a, 0)
    data["factory"] = model.describe()
    frozen = {}
    for t in (2, 8):
        configs = choices(t)
        scores = {k: [[] for _ in configs] for k in CANDIDATES}
        eligible = {k: [True for _ in configs] for k in CANDIDATES}
        for group, kind in enumerate(("decode", "prefill")):
            x = read_inputs(a.inputs, kind, t, group, 0, 1)
            with model.context(t):
                default = Arm(model, x, "A", configs[0])
                gold_logits, gold_p, gold_ids = default.native_route()
                target = default.forward().clone()
                ref = fp32_oracle(x, *model.weights[:2], gold_p, gold_ids)
                for name in CANDIDATES:
                    jobs = {}
                    gates = {}
                    for idx, cfg in enumerate(configs):
                        arm = Arm(model, x, name, cfg)
                        k = str(idx)
                        jobs[k] = Timed(arm.forward, arm.active)
                        passed = gate(jobs[k].output, target, ref, False)
                        if name in CUSTOM:
                            passed.update(route_check(arm, (gold_logits, gold_p, gold_ids)))
                            passed["passed"] &= passed["route_pass"]
                        guard_applies = True
                        if name in {"G", "G_native"}:
                            module = import_module(
                                "vllm_main_integration.01_standalone_metadata.small_align"
                            )
                            guard_applies = module.supports_small_align(
                                gold_ids, cfg["BLOCK_SIZE_M"], 64, None, None, False
                            )
                        passed["supported_shape_device"] = guard_applies
                        eligible[name][idx] &= passed["passed"] and guard_applies
                        gates[k] = passed
                    timing = paired(jobs, 7833 + group * 100 + t, a.train_rounds, eager=False)
                    vals = [
                        median(timing["samples_us"][f"{i}/graph"]["event"])
                        for i in range(len(configs))
                    ]
                    for idx, val in enumerate(vals):
                        scores[name][idx].append(val)
                    data["rows"].append(
                        dict(
                            kind=kind,
                            group=group,
                            layer=0,
                            live_t=t,
                            executed_t=t,
                            method=name,
                            configs=configs,
                            checks=gates,
                            timing=timing,
                        )
                    )
                    del jobs
        selected = {}
        for name in CANDIDATES:
            allowed = [i for i in range(len(configs)) if eligible[name][i]]
            if allowed:
                selected[name] = min(allowed, key=lambda i: mean(scores[name][i]))
        winner = min((n for n in selected if n != "A"), key=lambda n: mean(scores[n][selected[n]]))
        frozen[str(t)] = dict(
            configs={n: configs[i] for n, i in selected.items()},
            winner=winner,
            scores=scores,
            eligible=eligible,
            tile_space=configs,
        )
        print("frozen", t, winner, flush=True)
    out = a.out / "frozen.json"
    with out.open("x") as f:
        json.dump(frozen, f, indent=2)
    from .secondary import freeze

    freeze(a.out)


def route_check(arm, truth):
    logits, p, ids, sched = custom_routes(arm.x, arm.gate.weight, arm.cfg, arm.tag, diagnostic=True)
    native_logits, gp, gi = truth
    eq = torch.equal(ids, gi)
    pc = torch.allclose(p, gp, rtol=2e-5, atol=2e-6)
    lc = torch.allclose(logits.float(), native_logits.float(), rtol=0.03, atol=0.02)
    if sched is not None:
        check_grouped(ids.cpu().numpy(), *(z.cpu().numpy() for z in sched), arm.cfg["BLOCK_SIZE_M"])
    return dict(
        route_pass=eq and pc and lc,
        exact_slots=eq,
        prob_close=pc,
        logits_close=lc,
        probability_max_abs=float((p - gp).abs().max()),
        mismatch_slots=int((ids != gi).sum()),
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase",
        choices=[
            "train",
            "select",
            "confirm",
            "external",
            "shapes",
            "clock",
            "overlap",
            "stress",
            "matrices",
        ],
    )
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument(
        "--inputs", type=Path, default=HERE / "baseline" / "inputs" / "states.safetensors"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 8, 15])
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--train-rounds", type=int, default=9)
    return p


@torch.inference_mode()
def main():
    a = parser().parse_args()
    if PIN not in version("vllm"):
        raise RuntimeError(f"Requires the pinned vLLM build {PIN}, got {version('vllm')}")
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    with runfile(a.out / (a.phase + ".json.gz"), "pinned main " + a.phase) as data:
        data.update(
            version=version("vllm"),
            host_tiles=os.environ.get("PHASEMOE_TILES_JSON"),
            snapshot=str(a.snapshot),
            inputs=str(a.inputs),
            rounds=a.rounds,
        )
        data["benchmark_lf_sha256"] = {
            str(p.relative_to(HERE)): hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for folder in (
                "benchmarks",
                "01_standalone_metadata",
                "02_integrated_router",
                "03_two_token_grouping",
            )
            for p in sorted((HERE / folder).glob("*.py"))
        }
        data["python_executable"] = sys.executable
        data["torch_file"] = torch.__file__
        if a.phase == "train":
            train(a, data)
        elif a.phase == "matrices":
            from .matrices import run as controlled

            controlled(a, data)
        elif a.phase == "select":
            from .select import select

            select(a, data)
        else:
            from .confirmation import evaluate

            evaluate(a, data)


if __name__ == "__main__":
    main()
