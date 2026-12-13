"""Paired measurements of a row-tile boundary in PhaseMoE and the public vLLM BF16 kernels."""
# ruff: noqa: E402

import argparse
import hashlib
import json
import random
import sys
from dataclasses import asdict, replace
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from statistics import mean, median

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for folder in (ROOT, ROOT / "block_study", ROOT / "production_baseline"):
    sys.path.insert(0, str(folder))

from block_runtime import TILES, Block, weights
from common import errors, independent_reference
from method import load, paired, runfile
from phasemoe.triton_backend import KernelConfig
from tune import catalog as published_catalog
from workloads import fingerprint

from occupancy_cliff.production import (
    format_weights,
    load_published,
    prepare,
    public_call,
    public_parity,
)
from occupancy_cliff.routes import make_inputs, make_route

SCOPES = (
    ("phase", "down"),
    ("phase", "block"),
    ("vllm", "down"),
    ("vllm", "block"),
    ("public", "block"),
)
HIST = asdict(TILES[1])
MATCH16 = dict(
    BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=1, num_warps=4, SPLIT_K=1
)


def catalog(backend):
    if backend == "phase":
        configs = [asdict(c) for c in TILES]
        configs += [
            asdict(replace(TILES[1], block_m=m, block_k=k))
            for m, k in ((32, 32), (64, 32), (64, 64))
        ]
        return configs
    configs = published_catalog()
    for m in (32, 64):
        for k in (32, 64):
            configs.append(dict(MATCH16, BLOCK_SIZE_M=m, BLOCK_SIZE_K=k))
    return configs


def groups():
    return [
        (8, "boundary", ["16", "17"]),
        (16, "boundary", ["16", "17"]),
        (32, "boundary", ["15", "16", "17", "18", "mixed"]),
        (64, "boundary", ["16", "17"]),
        (32, "second", ["31", "32", "33"]),
    ]


def casekey(e, shape):
    return f"{e}/{shape}"


def checked(actual, expected):
    if torch.equal(actual, expected):
        return {"passed": True, "bitwise": True, "max_abs": 0.0, "relative_l2": 0.0}
    result = errors(actual, expected)
    if not result["passed"]:
        raise ValueError(result)
    return {k: result[k] for k in ("passed", "max_abs", "relative_l2")} | {"bitwise": False}


class Case:
    def __init__(self, e, shape, seed, w, packed, module, independent):
        self.w, self.packed, self.module = w, packed, module
        if shape.startswith("pairs"):
            cpu = make_route(e, 16, seed, crossing_pairs=int(shape[5:]))
        elif shape == "mixed":
            cpu = make_route(e, 16, seed, redistributed=True)
        else:
            cpu = make_route(e, int(shape), seed)
        self.r = cpu.to("cuda")
        self.x = make_inputs(cpu.num_tokens, seed).to("cuda")
        self.counts = torch.bincount(cpu.expert_ids.flatten(), minlength=64).tolist()
        self.meta = {
            "tokens": cpu.num_tokens,
            "assignments": cpu.expert_ids.numel(),
            "counts": self.counts,
            "route_sha": fingerprint(cpu),
            "active_experts": sum(n > 0 for n in self.counts),
        }
        ref = Block(self.x, w, self.r, TILES[1])
        self.expected = ref.run().clone()
        self.hidden = ref.hidden[ref.packed.inverse].contiguous()
        self.expected_down = ref.proj[ref.packed.inverse].contiguous()
        if independent:
            self.meta["staged_reference"] = checked(
                self.expected, independent_reference(self.x, w, self.r, rounded=True)
            )
            self.meta["math_reference"] = checked(
                self.expected, independent_reference(self.x, w, self.r)
            )
            ids = cpu.expert_ids.reshape(-1)
            oracle = torch.empty_like(self.expected_down)
            for expert in torch.unique(ids).tolist():
                pos = torch.where(ids == expert)[0].to("cuda")
                oracle[pos] = (self.hidden[pos].float() @ w.down[expert].float()).to(torch.bfloat16)
            self.meta["down_reference"] = checked(self.expected_down, oracle)


class Arm:
    """Bind real device buffers and retain each graph's returned output for independent checks."""

    def __init__(self, c, backend, scope, cfg):
        self.info = {"config": cfg}
        if backend == "public":
            self.fn = public_call(c.x, c.packed, c.r, cfg)

            def restore(value):
                return value

            bm = cfg["BLOCK_SIZE_M"]
        else:
            if backend == "phase":
                plan = Block(c.x, c.w, c.r, KernelConfig(**cfg))
                plan.run()
                bm = cfg["block_m"]
            else:
                plan = prepare(c.module, c.x, c.packed, c.r, cfg)
                plan.run()
                bm = plan.bm
                self.info["device_padded"] = int(plan.padded.item())
            if scope == "block":
                self.fn = plan.run

                def restore(value):
                    return value
            elif backend == "phase":
                plan.hidden.copy_(c.hidden[plan.packed.assignment_ids])

                def down():
                    plan.down()
                    return plan.proj

                self.fn = down

                def restore(value):
                    return value[plan.packed.inverse]
            else:
                plan.hidden.copy_(c.hidden)

                def down():
                    plan.down()
                    return plan.z

                self.fn = down

                def restore(value):
                    return value.view(-1, c.x.shape[1])

        useful = sum((n + bm - 1) // bm for n in c.counts)
        self.info.update(row_tile=bm, useful_tiles=useful, occupied_tile_slots=useful * bm)
        if self.info.get("device_padded", useful * bm) != useful * bm:
            raise ValueError(("misaligned production metadata", self.info))
        expected = c.expected_down if scope == "down" else c.expected
        self.info["eager_check"] = checked(restore(self.fn()), expected)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.captured = self.fn()
        self.graph.replay()
        self.info["graph_check"] = checked(restore(self.captured), expected)


def write_new(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def provenance(d):
    for folder in (HERE, ROOT / "production_baseline"):
        for p in folder.glob("*.py"):
            d["source_lf_sha256"][p.relative_to(ROOT).as_posix()] = hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()


def train(args):
    if args.frozen.exists():
        raise FileExistsError(args.frozen)
    records = {}
    with runfile(args.output, "occupancy cliff training") as d:
        provenance(d)
        module = load_published(args.wheel)
        w = weights()
        pw = format_weights(w)
        d["catalog"] = {family: catalog(family) for family in ("phase", "vllm", "public")}
        for seed in (101, 202):
            grid = [(e, s) for e, _, shapes in groups() for s in shapes]
            random.Random(seed).shuffle(grid)
            for e, s in grid:
                case = Case(e, s, seed, w, pw, module, False)
                entry = {"seed": seed, "e": e, "shape": s, "work": case.meta, "scopes": {}}
                for backend, scope in SCOPES:
                    configs = d["catalog"][backend]
                    arms = [Arm(case, backend, scope, cfg) for cfg in configs]
                    fns = {str(i): a.graph.replay for i, a in enumerate(arms)}
                    timer = paired(fns, seed + e, n=args.rounds, warm=2)
                    values = [
                        median(timer["samples_us"][str(i)]["event"]) for i in range(len(arms))
                    ]
                    label = f"{backend}/{scope}"
                    records.setdefault((casekey(e, s), label), []).append(
                        [v / min(values) for v in values]
                    )
                    entry["scopes"][label] = {"timing": timer, "checked": [a.info for a in arms]}
                    del arms, fns
                d["rows"].append(entry)
                print("trained", seed, e, s, flush=True)
        winners = {}
        for (shape, label), norm in records.items():
            cs = d["catalog"][label.split("/")[0]]
            idx = min(range(len(cs)), key=lambda i: mean(seed[i] for seed in norm))
            winners.setdefault(shape, {})[label] = cs[idx]
        d["winners"] = winners
    write_new(
        args.frozen,
        {
            "training_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            "training_seeds": [101, 202],
            "choices": winners,
        },
    )


@lru_cache
def prior_device_table():
    filename = "E=64,N=1024,device_name=" + torch.cuda.get_device_name().replace(" ", "_") + ".json"
    return {
        int(k): v
        for k, v in load(ROOT / "production_baseline/configs" / filename).items()
        if k != "triton_version"
    }


def selections(e, s, table, supplement):
    base = table[casekey(e, "16" if supplement else s)]
    arms = [("fixed16", "phase", scope, HIST) for scope in ("down", "block")]
    arms.extend((family, family, scope, base[f"{family}/{scope}"]) for family, scope in SCOPES)
    if not supplement and e == 32 and s in ("15", "16", "17", "18", "mixed"):
        previous = prior_device_table()
        tokens = e * (16 if s == "mixed" else int(s)) // 8
        native_cfg = previous[min(previous, key=lambda t: abs(t - tokens))]
        arms.append(("public_prior", "public", "block", native_cfg))
    if not supplement and e == 32 and s in ("16", "17", "mixed"):
        for family, scope in (("vllm", "down"), ("vllm", "block"), ("public", "block")):
            at16 = table[casekey(e, "16")][f"{family}/{scope}"]
            arms.append((family + "_at16", family, scope, at16))
        for m in (16, 32):
            for scope in ("down", "block"):
                arms.append((f"vllm_bm{m}", "vllm", scope, dict(MATCH16, BLOCK_SIZE_M=m)))
    return arms


def evaluate(args):
    frozen = load(args.frozen)
    with runfile(args.output, "occupancy cliff " + args.mode) as d:
        provenance(d)
        module = load_published(args.wheel)
        w = weights()
        pw = format_weights(w)
        d["frozen_sha256"] = hashlib.sha256(args.frozen.read_bytes()).hexdigest()
        d["selection"] = frozen
        supplement = args.mode == "dose"
        for seed in args.seeds:
            grid = (
                [(32, "dose", ["16", "pairs1", "pairs4", "pairs8", "mixed"])]
                if supplement
                else groups()
            )
            random.Random(seed).shuffle(grid)
            for e, group, shapes in grid:
                cases = {}
                cache = {}
                fns = {}
                details = {}
                for s in shapes:
                    c = Case(e, s, seed, w, pw, module, True)
                    cases[s] = c.meta
                    for name, family, scope, cfg in selections(e, s, frozen["choices"], supplement):
                        key = (s, family, scope, tuple(sorted(cfg.items())))
                        if key not in cache:
                            cache[key] = Arm(c, family, scope, cfg)
                        a = cache[key]
                        tag = f"{s}/{scope}/{name}"
                        details[tag] = a.info
                        if (
                            family == "public"
                            and seed == args.seeds[0]
                            and "public_parity" not in a.info
                        ):
                            a.info["public_parity"] = public_parity(module, c.x, pw, c.r, cfg)
                        fns[tag + "/eager"] = a.fn
                        fns[tag + "/graph"] = a.graph.replay
                timer = paired(fns, seed + e, n=args.rounds, warm=3)
                d["rows"].append(
                    {
                        "seed": seed,
                        "e": e,
                        "group": group,
                        "shapes": cases,
                        "arms": details,
                        "timing": timer,
                    }
                )
                print("confirmed", seed, e, group, len(fns), flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "confirm", "dose"])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--frozen", default=HERE / "frozen.json", type=Path)
    p.add_argument("--wheel", type=Path, help="Directory containing the pinned vllm package")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 11, 22, 37, 53])
    args = p.parse_args()
    if args.wheel is None:
        package = find_spec("vllm")
        if package is None or not package.origin:
            p.error("Use the complete vLLM 0.11.2 environment and pass --wheel if needed")
        args.wheel = Path(package.origin).resolve().parents[1]
    if args.rounds is None:
        args.rounds = 7 if args.mode == "train" else 24
    if args.rounds < 1 or set(args.seeds) & {101, 202}:
        p.error("Use positive rounds and held-out evaluation seeds")
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
