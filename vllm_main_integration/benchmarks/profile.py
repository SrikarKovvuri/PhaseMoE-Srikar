"""Trace actual resident-layer factory calls and test sensitivity to recent layer reuse."""

import argparse
import hashlib
import json
import math
import random
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from router_generated_schedule.measure import graph, runfile

from ..profiling.summarize import save_csv, stage_tables
from .run import PIN, SHAPES, model_for, read_inputs
from .variants import Arm, guarded_default


@triton.jit
def _range_begin(marker):
    tl.store(marker + tl.program_id(0), 1)


@triton.jit
def _range_end(marker):
    tl.store(marker + tl.program_id(0), 2)


def capture(jobs, rounds):
    order = [(name, i) for i in range(rounds) for name in jobs]
    random.Random(6829).shuffle(order)
    marker = torch.empty(len(order) + 3, dtype=torch.int32, device="cuda")
    _range_begin[(1,)](marker)
    _range_end[(1,)](marker)
    for call in jobs.values():
        call()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        _range_begin[(1,)](marker)
        _range_end[(1,)](marker)
        for index, (name, _) in enumerate(order, 2):
            _range_begin[(index,)](marker)
            jobs[name]()
            _range_end[(index,)](marker)
        _range_begin[(1,)](marker)
        _range_end[(1,)](marker)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as directory:
        trace_path = Path(directory) / "trace.json"
        prof.export_chrome_trace(str(trace_path))
        events = [
            e
            for e in json.loads(trace_path.read_text())["traceEvents"]
            if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}
        ]
    runs = []
    for index, (name, trial) in enumerate(order, 2):
        tags = {
            e["name"]: e
            for e in events
            if e["name"].startswith("_range_") and e["args"]["grid"][0] == index
        }
        if len(tags) != 2:
            raise RuntimeError(f"Missing CUPTI guard at {name}/{index}")
        begin, end = tags["_range_begin"], tags["_range_end"]
        inside = sorted(
            (
                e
                for e in events
                if begin["ts"] + begin["dur"] - 0.05 <= e["ts"] < end["ts"]
                and not e["name"].startswith("_range_")
            ),
            key=lambda e: e["ts"],
        )
        if not inside or any(e["args"].get("stream") != begin["args"]["stream"] for e in inside):
            raise RuntimeError("Unexpected trace interval or stream")
        runs.append(dict(method=name, trial=trial, events=inside))
    return runs


def input_rows(args, t, layer, group=2):
    kind = "decode" if t <= 8 else "prefill"
    try:
        return read_inputs(args.inputs, kind, t, group, layer, 1)
    except ValueError:
        if t != 128:
            raise
        return torch.cat(
            [read_inputs(args.inputs, kind, 64, g, layer, 1) for g in (group, group + 1)], dim=0
        )


def trace_model(args, model, data):
    shapes = []
    for t in args.shapes:
        x = input_rows(args, t, 0)
        with model.context(t):
            cfg = guarded_default(t)
            methods = ["A", "G_native"]
            if t in (2, 8):
                methods += ["E", "B", "C", "D", "F"]
            jobs, graphs = {}, []
            gold = Arm(model, x, "A", cfg)
            logits, probs, ids = gold.native_route()
            counts = torch.bincount(ids.flatten().long(), minlength=64).cpu().tolist()
            for tag in methods:
                arm = Arm(model, x, tag, cfg)

                def eager(a=arm):
                    # A enters the untouched model factory with no config override.
                    with a.active(override=False):
                        return a.forward()

                g, out = graph(eager)
                jobs[tag + "/graph"] = g.replay
                jobs[tag + "/eager"] = eager
                graphs.append((g, out))
            sampled = capture(jobs, args.trace_reps)
            data["rows"].append(dict(t=t, tile=cfg, counts=counts, samples=sampled))
            graphs.clear()
        native_sample = next(s for s in sampled if s["method"] == "A/graph")
        syms = [e["name"] for e in native_sample["events"]]
        prep = next((s for s in syms if "small_batch_expert" in s or "align_block_size" in s), None)
        fill = next((s for s in syms if "FillFunctor" in s), None)
        if prep is None and fill is None:
            raise RuntimeError(f"Unclassified stock preparation at T={t}: {syms}")
        direct = prep is None
        bm, bn = cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"]
        live_tiles = t * 8 if direct else sum(math.ceil(n / bm) for n in counts)
        workspace = model.runner.routed_experts.quant_method.moe_kernel.fused_experts
        shapes.append(
            dict(
                t=t,
                dispatch="direct" if direct else "grouped",
                prep_symbol=prep or fill,
                bm=bm,
                bn=bn,
                active=sum(n > 0 for n in counts),
                live_row_tiles=live_tiles,
                useful_fc1_ctas=live_tiles * math.ceil(2048 / bn),
                useful_fc2_ctas=live_tiles * math.ceil(2048 / bn),
                expert_cls=type(workspace).__name__,
                output_bytes=2 * t * 2048,
                fc1_logical_bytes=2 * t * 8 * 2048,
                swiglu_logical_bytes=2 * t * 8 * 1024,
                fc2_logical_bytes=2 * t * 8 * 2048,
                logits_bytes=logits.numel() * logits.element_size(),
                slot_bytes=probs.numel() * probs.element_size() + ids.numel() * ids.element_size(),
            )
        )
        print("traced", t, shapes[-1]["dispatch"], flush=True)
    stage_tables(data["rows"], args.out)
    save_csv(args.out / "dispatch.csv", shapes)


def cache_test(args, model, data):
    # Distinct pretrained expert weights remain device resident. History is outside timing.
    other = model_for(args, 8)
    summaries = []
    for t in (2, 8, 32):
        for group in range(2, 7):
            with other.context(t):
                previous, buffer = graph(other.bind(input_rows(args, t, 8, group)))
            with model.context(t):
                x = input_rows(args, t, 0, group)
                cfg = guarded_default(t)
                names = ["A", "G_native", "D"] if t in (2, 8) else ["A", "G_native"]
                graphs = {}
                for name in names:
                    arm = Arm(model, x, name, cfg)
                    with arm.active(override=False):
                        graphs[name] = graph(arm.forward)
                cases = [(n, h) for h in ("same", "layer8") for n in names]
                rng = random.Random(7601 + t * 10 + group)
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                end.record()
                end.synchronize()
                times = {n + "/" + h: {"event": [], "wall": []} for n, h in cases}
                orders = []
                for i in range(args.cache_rounds):
                    rng.shuffle(cases)
                    orders.append([n + "/" + h for n, h in cases])
                    for name, history in cases:
                        target = graphs[name][0]
                        (target if history == "same" else previous).replay()
                        torch.cuda.synchronize()
                        a = time.perf_counter_ns()
                        start.record()
                        target.replay()
                        end.record()
                        end.synchronize()
                        wall = (time.perf_counter_ns() - a) / 1000
                        times[name + "/" + history]["event"].append(start.elapsed_time(end) * 1000)
                        times[name + "/" + history]["wall"].append(wall)
                for name, history in cases:
                    for clock, xs in times[name + "/" + history].items():
                        summaries.append(
                            dict(
                                t=t,
                                group=group,
                                arm=name,
                                history=history,
                                clock=clock,
                                median_us=median(xs),
                                p95_us=sorted(xs)[math.ceil(0.95 * len(xs)) - 1],
                            )
                        )
                data["rows"].append(
                    dict(t=t, group=group, timing=dict(orders=orders, samples_us=times))
                )
                del graphs, buffer, previous
    save_csv(args.out / "cache_trials.csv", summaries)


@torch.inference_mode()
def main(args):
    if PIN not in version("vllm"):
        raise RuntimeError(f"Wrong pinned runtime: {version('vllm')}")
    args.out.mkdir(exist_ok=True, parents=True)
    model = model_for(args, 0)
    if args.phase == "counter":
        with model.context(8):
            fn = model.bind(input_rows(args, 8, 0))
            fn()
            torch.cuda.synchronize()
        return
    with runfile(args.out / (args.phase + ".json.gz"), "pinned factory " + args.phase) as data:
        data["model"] = model.describe()
        data["inputs"] = str(args.inputs)
        data["inputs_sha256"] = hashlib.sha256(args.inputs.read_bytes()).hexdigest()
        data["snapshot"] = str(args.snapshot)
        data["vllm"] = version("vllm")
        torch.set_float32_matmul_precision("highest")
        if args.phase == "trace":
            trace_model(args, model, data)
        else:
            cache_test(args, model, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["trace", "cache", "counter"])
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument(
        "--inputs",
        type=Path,
        default=Path("vllm_main_integration/baseline/inputs/states.safetensors"),
    )
    p.add_argument("--out", type=Path, default=Path("vllm_main_integration/profiling"))
    p.add_argument("--shapes", type=int, nargs="+", default=SHAPES)
    p.add_argument("--trace-reps", type=int, default=5)
    p.add_argument("--cache-rounds", type=int, default=50)
    main(p.parse_args())
