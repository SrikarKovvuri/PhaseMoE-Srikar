"""Independent vLLM tuning sensitivity for 32 experts at 16 and 17 assignments each."""

import argparse
import hashlib
import random
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

import torch
from triton.runtime.errors import OutOfResources

from occupancy_cliff import run

HERE = Path(__file__).resolve().parent
TRAIN = (113, 227)
CONFIRM = (67, 79, 83, 97, 109)
SHAPES = ("16", "17")
SCOPES = (("vllm", "down"), ("public", "block"))


def catalog(primary):
    unique = {}

    def add(cfg):
        # Triton's default number of pipeline stages on this CUDA target is three.
        key = tuple(sorted(({"num_stages": 3} | cfg).items()))
        unique.setdefault(key, cfg)

    anchors = []
    for shape in SHAPES:
        for backend, scope in SCOPES:
            cfg = primary[run.casekey(32, shape)][f"{backend}/{scope}"]
            if cfg not in anchors:
                anchors.append(cfg)
            add(cfg)
    # The first pass covers the Cartesian tile grid. Use one pipeline stage for
    # the largest tiles to avoid oversubscribing Ada shared memory.
    for m, n, k in product((16, 32, 64), (32, 64, 128, 256), (32, 64, 128)):
        stages = 1 if (m + n) * k * 4 > 90_000 else 2
        add(dict(run.MATCH16, BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k, num_stages=stages))
    # A separate local grid tests warp count, program grouping and stage count
    # at the primary winners without using confirmation labels.
    for cfg in anchors:
        for warps, group, stages in (
            (4, 1, 3),
            (4, 4, 3),
            (4, 8, 3),
            (8, 1, 2),
            (8, 4, 2),
            (8, 8, 3),
            (4, 1, 4),
        ):
            add(dict(cfg, num_warps=warps, GROUP_SIZE_M=group, num_stages=stages))
    return list(unique.values())


def setup_data(data, wheel, primary):
    run.provenance(data)
    data["primary_sha256"] = hashlib.sha256(primary.read_bytes()).hexdigest()
    module = run.load_published(wheel)
    w = run.weights()
    return module, w, run.format_weights(w)


def train(args, primary):
    if args.frozen.exists():
        raise FileExistsError(args.frozen)
    configs = catalog(primary)
    scores = defaultdict(dict)
    with run.runfile(args.output, "occupancy cliff focused training") as data:
        module, w, packed = setup_data(data, args.wheel, args.primary)
        data["catalog"] = configs
        for seed in TRAIN:
            jobs = list(product(SHAPES, SCOPES))
            random.Random(seed).shuffle(jobs)
            for shape, (backend, scope) in jobs:
                case = run.Case(32, shape, seed, w, packed, module, True)
                arms, excluded = {}, {}
                for i, cfg in enumerate(configs):
                    try:
                        arms[str(i)] = run.Arm(case, backend, scope, cfg)
                    except OutOfResources as exc:
                        excluded[str(i)] = str(exc)
                timing = run.paired(
                    {i: a.graph.replay for i, a in arms.items()}, seed + 32, n=9, warm=2
                )
                times = {i: median(sm["event"]) for i, sm in timing["samples_us"].items()}
                best = min(times.values())
                scores[shape, backend, scope][seed] = {i: t / best for i, t in times.items()}
                data["rows"].append(
                    dict(
                        seed=seed,
                        shape=shape,
                        backend=backend,
                        scope=scope,
                        work=case.meta,
                        timing=timing,
                        excluded=excluded,
                        arms={i: a.info for i, a in arms.items()},
                    )
                )
                print("trained", seed, shape, backend, scope, len(arms), flush=True)
                del arms, case
        choices = {}
        for (shape, backend, scope), seeds in scores.items():
            valid = set.intersection(*(set(seed_scores) for seed_scores in seeds.values()))
            i = min(
                sorted(valid, key=int), key=lambda i: mean(trial[i] for trial in seeds.values())
            )
            choices.setdefault(run.casekey(32, shape), {})[f"{backend}/{scope}"] = configs[int(i)]
        data["choices"] = choices
    run.write_new(
        args.frozen,
        dict(
            training_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
            train_seeds=TRAIN,
            choices=choices,
        ),
    )


def confirm(args, primary):
    frozen = run.load(args.frozen)
    with run.runfile(args.output, "occupancy cliff focused confirmation") as data:
        module, w, packed = setup_data(data, args.wheel, args.primary)
        data["focused_sha256"] = hashlib.sha256(args.frozen.read_bytes()).hexdigest()
        table = run.prior_device_table()
        for seed in CONFIRM:
            methods, details, shapes, cache = {}, {}, {}, {}
            for shape in SHAPES:
                case = run.Case(32, shape, seed, w, packed, module, True)
                shapes[shape] = case.meta
                key = run.casekey(32, shape)
                choice = []
                for backend, scope in SCOPES:
                    family = f"{backend}/{scope}"
                    choice.extend(
                        (
                            ("focused", backend, scope, frozen["choices"][key][family]),
                            ("primary", backend, scope, primary[key][family]),
                            ("fixed16", "phase", scope, run.HIST),
                        )
                    )
                prior = table[min(table, key=lambda t: abs(t - case.r.num_tokens))]
                choice.append(("prior", "public", "block", prior))
                for arm, backend, scope, cfg in choice:
                    ck = (shape, backend, scope, tuple(sorted(cfg.items())))
                    if ck not in cache:
                        a = run.Arm(case, backend, scope, cfg)
                        if backend == "public":
                            a.info["public_parity"] = run.public_parity(
                                module, case.x, packed, case.r, cfg
                            )
                        cache[ck] = a
                    a = cache[ck]
                    tag = f"{shape}/{scope}/{arm}"
                    details[tag] = a.info
                    methods[tag + "/eager"] = a.fn
                    methods[tag + "/graph"] = a.graph.replay
            timing = run.paired(methods, seed + 32, n=32, warm=4)
            data["rows"].append(dict(seed=seed, e=32, shapes=shapes, arms=details, timing=timing))
            print("confirmed", seed, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "confirm"))
    parser.add_argument("--wheel", type=Path, required=True, help="Parent of pinned vllm package")
    parser.add_argument("--primary", type=Path, default=HERE / "frozen.json")
    parser.add_argument("--frozen", type=Path, default=HERE / "focused.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = HERE / "raw" / f"focused_{args.mode}.json.gz"
    primary = run.load(args.primary)["choices"]
    (train if args.mode == "train" else confirm)(args, primary)


if __name__ == "__main__":
    main()
