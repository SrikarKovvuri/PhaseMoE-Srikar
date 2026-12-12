"""Follow up frozen D5's N=64 boundary at one and two tokens."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch

from direct_indexed.backend import prepare
from direct_indexed.experiments import base, checked, pick_tuning, resource

# isort: split

# The shared experiment bootstrap above selects the historical phasemoe package.
# ruff: noqa: E402
from baselines import cfg_for, set_input
from common import independent_reference
from comparison import cpu_route, plans
from method import graph, init_call, load, paired, runfile
from phasemoe.triton_backend import moe_triton

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SEEDS = (401, 503)
TEST_SEEDS = (601, 709, 811)
FAMILIES = {1: ("random",), 2: ("max", "min", "random")}
STAGES = ("gate", "down")
NARROW = (
    (16, 32, 4),
    (16, 64, 4),
    (32, 32, 4),
    (32, 64, 4),
    (32, 128, 4),
    (16, 64, 2),
    (32, 64, 2),
)


def tuning_for(d5, index):
    if index == 0:
        return d5
    n, k, warps = NARROW[index - 1]
    tile = {"n": n, "k": k, "warps": warps, "columns_first": False}
    return {"gate": tile, "down": tile, "combine_n": d5["combine_n"]}


def batch(t, family, seed):
    sources = [cpu_route(t, family, s).to("cuda") for s in (seed, seed + 97)]
    xs = [base.inputs(t, s) for s in (seed, seed + 97)]
    r = cpu_route(t, family, seed).to("cuda")
    x = xs[0].clone()

    def change(j):
        set_input(x, r, xs, sources, j % 2)

    return x, r, change


def verify(output, original, exact, rounded):
    checks = checked(output, original, exact, rounded)
    if not all(value["passed"] for value in checks.values()):
        raise ValueError(checks)
    return checks


def stage_screen(data, w, grouped, direct):
    score = defaultdict(lambda: defaultdict(list))
    selected = {}
    for t, families in FAMILIES.items():
        initial = pick_tuning(t, direct)
        catalog = [tuning_for(initial, idx) for idx in range(1 + len(NARROW))]
        for seed in TRAIN_SEEDS:
            for family in families:
                x, r, _ = batch(t, family, seed)
                original = moe_triton(x, w, r, strategy="grouped")
                exact = independent_reference(x, w, r)
                rounded = independent_reference(x, w, r, rounded=True)
                checks, compiled, first = {}, {}, {}
                kernels = {}
                buffers = None
                for i, choice in enumerate(catalog):
                    p = prepare(x, w, r, cfg_for(grouped, t), "D5", tuning=choice, buffers=buffers)
                    buffers = (p.hidden, p.proj, p.out)
                    first[i] = init_call(p.run)
                    checks[i] = verify(p.out, original, exact, rounded)
                    compiled[i] = {stage: resource(getattr(p, stage)) for stage in STAGES}
                    if not all(v["mma_bf16"] for v in compiled[i].values()):
                        raise RuntimeError(f"Missing BF16 MMA for {choice}")
                    kernels[i] = p
                timings = {}
                for stage in STAGES:
                    functions = {str(i): graph(getattr(p, stage)) for i, p in kernels.items()}
                    timing = paired(functions, seed + t, n=24, warm=4)
                    times = [median(timing["samples_us"][str(i)]["event"]) for i in kernels]
                    score[t][stage].append([v / min(times) for v in times])
                    timings[stage] = timing
                data["rows"].append(
                    dict(
                        phase="stage_screen",
                        t=t,
                        seed=seed,
                        family=family,
                        catalog=catalog,
                        init_us=first,
                        resources=compiled,
                        correctness=checks,
                        timing=timings,
                    )
                )
        ranks = {s: [median(values) for values in zip(*score[t][s])] for s in STAGES}
        ids = {s: min(range(len(catalog)), key=ranks[s].__getitem__) for s in STAGES}
        choice = {s: catalog[ids[s]][s] for s in STAGES}
        choice["combine_n"] = initial["combine_n"]
        selected[str(t)] = {"tuning": choice, "stage_scores": ranks, "candidate_ids": ids}
    return selected


def complete(data, selected, w, grouped, direct, *, training):
    seeds = TRAIN_SEEDS if training else TEST_SEEDS
    for t, families in FAMILIES.items():
        entry = selected[str(t)]
        if not training and not entry["qualified"]:
            continue
        scores = defaultdict(lambda: defaultdict(list))
        for seed in seeds:
            for family in families:
                x, r, change = batch(t, family, seed)
                cfg = cfg_for(grouped, t)
                if training:
                    methods = {"D": prepare(x, w, r, cfg, "D5", tuning=pick_tuning(t, direct))}
                else:
                    methods = plans(x, w, r, cfg, direct, include_direct=True)
                methods["N"] = prepare(x, w, r, cfg, "D5", tuning=entry["tuning"])
                fns, checks, first = {}, {}, {}
                for name, p in methods.items():
                    first[name] = init_call(p.run)
                    fns[name] = p.run
                    fns["graph_" + name] = graph(p.run)
                for j in (0, 1):
                    change(j)
                    refs = (
                        moe_triton(x, w, r, strategy="grouped"),
                        independent_reference(x, w, r),
                        independent_reference(x, w, r, rounded=True),
                    )
                    checks[j] = {}
                    for name, p in methods.items():
                        fns["graph_" + name]()
                        checks[j][name] = verify(p.out, *refs)
                timing = paired(fns, seed + t, n=32 if training else 64, warm=8, before=change)
                data["rows"].append(
                    dict(
                        phase="whole",
                        t=t,
                        seed=seed,
                        family=family,
                        timing=timing,
                        correctness=checks,
                        first_us=first,
                    )
                )
                for metric in ("event", "wall"):
                    sm = timing["samples_us"]
                    scores[seed][metric].append(
                        median(sm["graph_D"][metric]) / median(sm["graph_N"][metric])
                    )
        if training:
            ratios = {
                seed: {m: median(v) for m, v in metrics.items()} for seed, metrics in scores.items()
            }
            entry["graph_D_over_N_training"] = ratios
            changed = any(index != 0 for index in entry["candidate_ids"].values())
            entry["qualified"] = changed and all(
                v >= 1.01 for m in ratios.values() for v in m.values()
            )
        print(f"{'training' if training else 'confirmation'} T={t} complete", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "confirm"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    args = parser.parse_args()
    training = args.mode == "train"
    if training and args.frozen.exists():
        raise FileExistsError(args.frozen)
    with runfile(args.output, "direct narrow tile " + args.mode) as data:
        grouped = load(ROOT / "block_study/raw/tune.json.gz")
        direct = load(ROOT / "direct_indexed/frozen.json")
        w = base.weights()
        selected = stage_screen(data, w, grouped, direct) if training else load(args.frozen)
        complete(data, selected, w, grouped, direct, training=training)
        data["selected"] = selected
        if training:
            args.frozen.parent.mkdir(parents=True, exist_ok=True)
            with args.frozen.open("x") as stream:
                json.dump(selected, stream, indent=2)
                stream.write("\n")


if __name__ == "__main__":
    main()
