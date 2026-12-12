"""Screen historical tile configs and measure B0–B4 on fixed and changing routes."""

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import median

import torch
from block_runtime import ANCHORS, TILES, Block, anchor, inputs, route_for, weights
from common import errors, independent_reference
from method import graph, init_call, load, med, paired, runfile
from phasemoe.triton_backend import KernelConfig, moe_triton, prepare


@torch.inference_mode()
def tune(root):
    with runfile(root / "tune.json.gz", "baseline tuning") as d:
        w = weights()
        scores = {t: [] for t in ANCHORS}
        for seed in (101, 202):
            for t in ANCHORS:
                x = inputs(t, seed)
                r = route_for(t, "random", seed).to("cuda")
                reference = moe_triton(x, w, r, strategy="grouped").clone()
                blocks = [Block(x, w, r, cfg) for cfg in TILES]
                fns = {}
                first = []
                for i, b in enumerate(blocks):
                    first.append(init_call(b.run))
                    if not errors(b.out, reference)["passed"]:
                        raise RuntimeError((t, i))
                    fns[str(i)] = graph(b.run)
                row = paired(fns, seed + t, n=7 if t > 128 else 14)
                values = [med(row, str(i)) for i in range(len(blocks))]
                scores[t].append([v / min(values) for v in values])
                d["rows"].append(dict(t=t, seed=seed, timing=row, first_us=first))
                print("tuning", t, seed, flush=True)
        d["catalog"] = [asdict(c) for c in TILES]
        d["selected"] = {
            t: min(range(len(TILES)), key=lambda i: median(v[i] for v in trials))
            for t, trials in scores.items()
        }


def cfg_for(data, t):
    return KernelConfig(**data["catalog"][data["selected"][str(anchor(t))]])


def set_input(x, r, xs, rs, j):
    x.copy_(xs[j])
    r.expert_ids.copy_(rs[j].expert_ids)
    r.weights.copy_(rs[j].weights)


def stage_functions(b):
    return {"prep": b.metadata, "gate": b.gate, "down": b.down, "combine": b.combine}


@torch.inference_mode()
def evaluate(root):
    trained = load(root / "tune.json.gz")
    with runfile(root / "baselines.json.gz", "complete baseline comparisons") as d:
        w = weights()
        for seed in (0, 11, 22):
            for t in (1, 8, 32, 128, 512, 2048):
                cfg = cfg_for(trained, t)
                xs = [inputs(t, s) for s in (seed, seed + 1)]
                rs = [route_for(t, "random", s).to("cuda") for s in (seed, seed + 1)]
                x, r = inputs(t, seed), route_for(t, "random", seed).to("cuda")
                b = Block(x, w, r, cfg)
                pre = Block(x, w, r, cfg)
                metas = [prepare(v, cfg) for v in rs]

                def change(j):
                    j %= 2
                    set_input(x, r, xs, rs, j)
                    p, ends = metas[j]
                    for dest, src in zip(
                        (
                            pre.packed.assignment_ids,
                            pre.packed.inverse,
                            pre.packed.counts,
                            pre.packed.offsets,
                            pre.ends,
                        ),
                        (p.assignment_ids, p.inverse, p.counts, p.offsets, ends),
                    ):
                        dest.copy_(src)

                change(0)
                orig = partial(moe_triton, x, w, r, strategy="grouped")
                hist_tuned = partial(moe_triton, x, w, r, strategy="grouped", config=cfg)
                fns = {"B0": orig, "old_tuned": hist_tuned, "B1": b.run, "B3": pre.compute}
                allocation = {}
                for k, fn in list(fns.items()):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                    fn()
                    torch.cuda.synchronize()
                    allocation[k] = torch.cuda.max_memory_allocated() - base
                capture = {}
                for k, fn in (("B2", b.run), ("B4", pre.compute)):
                    import time

                    tic = time.perf_counter()
                    fns[k] = graph(fn)
                    capture[k] = (time.perf_counter() - tic) * 1e6
                checks = []
                for j in (0, 1, 0):
                    change(j)
                    ref = orig()
                    torch.cuda.synchronize()
                    for key, obj in (("B2", b), ("B4", pre)):
                        fns[key]()
                        c = errors(obj.out, ref)
                        if not c["passed"]:
                            raise RuntimeError((key, t, c))
                        checks.append(c)
                small = (
                    errors(b.out, independent_reference(x, w, r, rounded=True)) if t <= 32 else None
                )
                if small and not small["passed"]:
                    raise RuntimeError(small)
                for mode in ("fixed", "changing"):
                    timing = paired(
                        fns,
                        seed + t,
                        n=12 if t < 512 else 5,
                        before=change if mode == "changing" else None,
                    )
                    d["rows"].append(
                        dict(
                            seed=seed,
                            t=t,
                            route_mode=mode,
                            config=asdict(cfg),
                            timing=timing,
                            change_checks=checks,
                            staged_oracle=small,
                            incremental_allocator_peak_bytes=allocation,
                            capture_and_warm_us=capture,
                            workspace_bytes=sum(
                                z.numel() * z.element_size()
                                for z in (
                                    b.hidden,
                                    b.proj,
                                    b.out,
                                    b.pack.values,
                                    b.pack.temp,
                                    b.pack.arange,
                                    b.pack.ones,
                                    b.ends,
                                    b.packed.assignment_ids,
                                    b.packed.inverse,
                                    b.packed.counts,
                                    b.packed.offsets,
                                )
                            ),
                        )
                    )
                b.run()
                stages = stage_functions(b)
                both = dict(stages)
                both.update({"graph_" + k: graph(fn) for k, fn in stages.items()})
                d["rows"][-1]["isolated_stages"] = paired(both, seed + t, n=12)
                print("baseline", t, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["tune", "evaluate"])
    p.add_argument("--root", type=Path, default=Path("block_study/raw"))
    args = p.parse_args()
    (tune if args.action == "tune" else evaluate)(args.root)
