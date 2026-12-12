"""Isolated preprocessor tuning and held-out fixed/changing route confirmation."""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from statistics import median

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "investigation"))
import bootstrap  # noqa: E402,F401
from common import Record, TelemetryLog, setup  # noqa: E402
from phasemoe.routing import Routing  # noqa: E402
from phasemoe.triton_backend import KernelConfig  # noqa: E402
from phasemoe.triton_backend import prepare as historical  # noqa: E402

from metadata_fusion.fused import candidate_modes, prepare  # noqa: E402
from metadata_fusion.validate import patterns, tensors, validate  # noqa: E402

TOKENS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048)
CONTROL = ("historical", "torch_out")


def torch_out(route, bm):
    ids = route.expert_ids.flatten()
    order = torch.empty_like(ids)
    keys = torch.empty_like(ids)
    inverse = torch.empty_like(ids)
    seq = torch.arange(len(ids), device=ids.device)
    counts = torch.empty(64, device=ids.device, dtype=ids.dtype)
    offsets = torch.empty(65, device=ids.device, dtype=ids.dtype)
    offsets[0] = 0
    tail = offsets[1:]
    tiles, ends = torch.empty_like(counts), torch.empty_like(counts)
    ones = torch.ones_like(ids)
    from phasemoe.routing import PackedRouting

    def run():
        torch.sort(ids, stable=True, out=(keys, order))
        inverse.scatter_(0, order, seq)
        counts.zero_()
        counts.scatter_add_(0, ids, ones)
        torch.cumsum(counts, dim=0, out=tail)
        torch.add(counts, bm - 1, out=tiles)
        tiles.floor_divide_(bm)
        torch.cumsum(tiles, dim=0, out=ends)

    return (PackedRouting(order, inverse, counts, offsets), ends), run


def capture(fn, repeats):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            fn()
    return graph


def measure(methods, ids, route_pool, changing, seed, mode, rounds):
    calls = 8 if mode == "graph" else 1
    graphs = {k: capture(fn, calls) for k, fn in methods.items()} if mode == "graph" else {}
    functions = {k: g.replay for k, g in graphs.items()} if graphs else methods
    for _ in range(8):
        for fn in functions.values():
            fn()
    torch.cuda.synchronize()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    stop.synchronize()
    data = {name: {"event_us": [], "wall_us": [], "submit_us": []} for name in functions}
    orders = []
    rng = random.Random(seed)
    for i in range(rounds):
        ids.copy_(route_pool[i % len(route_pool) if changing else 0])
        torch.cuda.synchronize()
        order = list(functions)
        rng.shuffle(order)
        orders.append(order)
        for name in order:
            t = time.perf_counter_ns()
            start.record()
            a = time.perf_counter_ns()
            functions[name]()
            b = time.perf_counter_ns()
            stop.record()
            stop.synchronize()
            wall = (time.perf_counter_ns() - t) * .001 / calls
            data[name]["wall_us"].append(wall)
            data[name]["event_us"].append(start.elapsed_time(stop) * 1000 / calls)
            data[name]["submit_us"].append((b - a) * .001 / calls)
    return {"samples_per_strategy": rounds, "calls_per_sample": calls, "round_orders": orders,
            "route_changes_between_rounds": changing, "strategies": data}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "confirm"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    args = p.parse_args()
    if args.mode == "train" and args.frozen.exists():
        p.error("Choose an unused frozen output")
    setup()
    sources = {path.name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for path in [HERE / "fused.py", HERE / "warp.cu", HERE / "study.py", HERE / "validate.py"]}
    frozen = json.loads(args.frozen.read_text()) if args.mode == "confirm" else {"sources": sources, "choices": {}}
    if frozen["sources"] != sources:
        raise ValueError("Measured source changed after training")
    run = Record(args.output, "metadata_isolation_" + args.mode, {"mode": args.mode, "frozen": str(args.frozen)})
    run.data.update(metadata_sources=sources, tokens=TOKENS, seconds_exclude_compilation=True,
                    candidate_selection="min graph median per T, training seed 101; eager plus graph confirmations",
                    graph_note="8 repeats on one route per replay; change route outside measured boundaries")
    seeds = [101] if args.mode == "train" else [0, 11, 22]
    with TelemetryLog(args.output.with_suffix(".telemetry.csv")):
        try:
            for seed in seeds:
                cases = list(TOKENS)
                random.Random(seed).shuffle(cases)
                for t in cases:
                    pool = [x.cuda() for x in patterns(t, seed)]
                    ids = pool[0].clone()
                    route = Routing(ids, torch.ones_like(ids, dtype=torch.float32), 64)
                    config = KernelConfig()
                    funcs = {"historical": lambda: historical(route, config)}
                    modes = candidate_modes(ids.numel()) if args.mode == "train" else [frozen["choices"][str(t)]]
                    builds, resources, verified = {}, {}, {}
                    outputs = {}
                    for name in ["torch_out", *modes]:
                        start = time.perf_counter_ns()
                        outputs[name], fn = torch_out(route, 16) if name == "torch_out" else prepare(ids, 16, name)
                        fn()
                        torch.cuda.synchronize()
                        builds[name] = (time.perf_counter_ns() - start) / 1e6
                        funcs[name] = fn
                        if hasattr(fn, "describe"):
                            resources[name] = fn.describe()
                    # Evaluate tensors even when graph replays reuse the same allocation.
                    for name, data in outputs.items():
                        fn = funcs[name]
                        g = capture(fn, 1)
                        for pattern in pool:
                            ids.copy_(pattern)
                            for index, value in enumerate(tensors(data)):
                                # Torch's control initializes offset zero once by contract.
                                # All other positions and all fused outputs are overwritten.
                                target = value[1:] if name == "torch_out" and index == 3 else value
                                target.fill_(-73)
                            g.replay()
                            validate(ids, 16, data)
                        verified[name] = len(pool)
                    ids.copy_(pool[0])
                    result = {"tokens": t, "seed": seed, "resources": resources, "first_build_and_call_ms": builds,
                              "exact_graph_change_checks": verified, "measurements": {}}
                    for changing in ([False] if args.mode == "train" else [False, True]):
                        phase = "changing" if changing else "fixed"
                        result["measurements"][phase] = {
                            mode: measure(funcs, ids, pool, changing, seed + t, mode,
                                          rounds=24 if args.mode == "train" else 48)
                            for mode in ("eager", "graph")}
                    if args.mode == "train":
                        scores = result["measurements"]["fixed"]["graph"]["strategies"]
                        frozen["choices"][str(t)] = min(modes, key=lambda name: median(scores[name]["event_us"]))
                    run.data["rows"].append(result)
                    run.save()
                    print(f"{args.mode} seed={seed}, T={t}: {frozen['choices'][str(t)]}", flush=True)
            run.finish()
            if args.mode == "train":
                frozen["training_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
                args.frozen.parent.mkdir(parents=True, exist_ok=True)
                with args.frozen.open("x") as output:
                    json.dump(frozen, output, indent=2)
                    output.write("\n")
        except Exception as exc:
            run.data.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            run.save()
            raise


if __name__ == "__main__":
    main()
