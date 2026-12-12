"""Profile complete calls between device markers after one-call CUPTI census discrepancies."""

import argparse
import json
import random
import tempfile
from functools import partial
from pathlib import Path

import torch
import triton
import triton.language as tl
from baselines import cfg_for
from block_runtime import ROOT, inputs, weights
from comparison import cpu_route, plans
from method import graph, load, runfile
from phasemoe.triton_backend import moe_triton


@triton.jit
def _profile_guard_open(Sig):
    tl.store(Sig + tl.program_id(0), 1)


@triton.jit
def _profile_guard_close(Sig):
    tl.store(Sig + tl.program_id(0), 2)


def capture(methods):
    schedule = []
    for trial in range(4):
        names = list(methods)
        random.Random(940 + trial).shuffle(names)
        for name in names:
            schedule.append({"tag": len(schedule) + 2, "method": name, "trial": trial})

    sentinel = torch.empty(len(schedule) + 3, device="cuda", dtype=torch.int32)
    for fn in methods.values():
        fn()
    _profile_guard_open[(1,)](sentinel, num_warps=1)
    _profile_guard_close[(1,)](sentinel, num_warps=1)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profiler:
        # The first and last marker pair sit outside the measured calls.
        _profile_guard_open[(1,)](sentinel, num_warps=1)
        _profile_guard_close[(1,)](sentinel, num_warps=1)
        for entry in schedule:
            tag = entry["tag"]
            # Grid X uniquely identifies the interval even if outer activities get dropped.
            _profile_guard_open[(tag,)](sentinel, num_warps=1)
            methods[entry["method"]]()
            _profile_guard_close[(tag,)](sentinel, num_warps=1)
        _profile_guard_open[(1,)](sentinel, num_warps=1)
        _profile_guard_close[(1,)](sentinel, num_warps=1)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.json"
        profiler.export_chrome_trace(str(path))
        activities = json.loads(path.read_text())["traceEvents"]
    events = []
    for event in activities:
        if event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        args = event.get("args", {})
        events.append(
            dict(
                cat=event["cat"],
                name=event["name"],
                ts_us=event["ts"],
                dur_us=event["dur"],
                grid=args.get("grid"),
                stream=args.get("stream"),
            )
        )
    return {"schedule": schedule, "events": sorted(events, key=lambda e: e["ts_us"])}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tuned = load(ROOT / "block_study/raw/tune.json.gz")
    direct = load(ROOT / "direct_indexed/frozen.json")
    with runfile(args.output, "guarded kernel census") as run:
        w = weights()
        for t in (1, 128):
            x = inputs(t, 0)
            route = cpu_route(t, "max", 0).to("cuda")
            methods = plans(x, w, route, cfg_for(tuned, t), direct, t <= 32)
            funcs = {k: plan.run for k, plan in methods.items()}
            funcs.update({"graph_" + k: graph(plan.run) for k, plan in methods.items()})
            b = methods["B"]
            funcs.update(
                B0=partial(moe_triton, x, w, route, strategy="grouped"),
                B3=b.compute,
                B4=graph(b.compute),
                metadata_B=b.metadata,
                metadata_F=methods["F"].metadata,
            )
            run["rows"].append({"t": t, **capture(funcs)})
            print("guarded census", t, flush=True)


if __name__ == "__main__":
    main()
