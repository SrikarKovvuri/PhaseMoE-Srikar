"""One-call CUDA timelines and rotation of real, independent full weight banks."""

import argparse
import collections
import tempfile
from functools import partial
from pathlib import Path

import torch
from baselines import cfg_for
from block_runtime import ROOT, inputs, weights
from common import errors
from comparison import cpu_route, plans
from method import graph, load, paired, runfile
from phasemoe.triton_backend import moe_triton


def inspect_trace(fn):
    fn()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.json"
        prof.export_chrome_trace(str(path))
        events = load(path)["traceEvents"]
    kernel = [
        {
            "name": e["name"],
            "stream": e["args"].get("stream"),
            "grid": e["args"].get("grid"),
            "dur_us": e["dur"],
            "ts_us": e["ts"],
        }
        for e in events
        if e.get("cat") == "kernel"
    ]
    return {
        "kernels": kernel,
        "count": len(kernel),
        "additional_peak_bytes": peak,
        "runtime_calls": dict(
            collections.Counter(e["name"] for e in events if e.get("cat") == "cuda_runtime")
        ),
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    bt = load(ROOT / "block_study/raw/tune.json.gz")
    dt = load(ROOT / "direct_indexed/frozen.json")
    with runfile(args.output, "cache controls and CUPTI") as d:
        banks = [weights(1), weights(31)]
        for t in (1, 8, 32, 128):
            cfg = cfg_for(bt, t)
            for seed in (0, 11, 22):
                xs = [inputs(t, s) for s in (seed, seed + 97)]
                rs = [cpu_route(t, "max", s).to("cuda") for s in (seed, seed + 97)]
                buffers = [src.clone() for src in xs]
                r = cpu_route(t, "max", seed).to("cuda")
                methods = [plans(x, w, r, cfg, dt, t <= 32) for w in banks for x in buffers]
                for j, arm in enumerate(methods):
                    ref = moe_triton(buffers[j % 2], banks[j // 2], r, strategy="grouped")
                    for k, v in arm.items():
                        v.run()
                        if not errors(v.out, ref)["passed"]:
                            raise RuntimeError((k, j))
                functions = [
                    {
                        **{k: v.run for k, v in arm.items()},
                        **{"graph_" + k: graph(v.run) for k, v in arm.items()},
                    }
                    for arm in methods
                ]
                if seed == 0:
                    book = methods[0]["B"]
                    fns = dict(functions[0])
                    fns.update(
                        {
                            "B0": partial(moe_triton, buffers[0], banks[0], r, strategy="grouped"),
                            "B3": book.compute,
                            "B4": graph(book.compute),
                            "metadata_B": book.metadata,
                            "metadata_F": methods[0]["F"].metadata,
                        }
                    )
                    d.setdefault("profiles", {})[t] = {
                        k: inspect_trace(fn) for k, fn in fns.items()
                    }
                for mode in (
                    "fixed",
                    "change_input",
                    "change_route",
                    "rotate_input_address",
                    "rotate_weights",
                    "change_all",
                ):
                    index = [0]

                    def change(j):
                        bank = j % 2
                        weight_index = bank if mode in ("rotate_weights", "change_all") else 0
                        input_index = bank if mode in ("rotate_input_address", "change_all") else 0
                        index[0] = 2 * weight_index + input_index
                        buffers[input_index].copy_(
                            xs[bank if mode in ("change_input", "change_all") else 0]
                        )
                        target = rs[bank if mode in ("change_route", "change_all") else 0]
                        r.expert_ids.copy_(target.expert_ids)
                        r.weights.copy_(target.weights)

                    fns = {k: (lambda key=k: functions[index[0]][key]()) for k in functions[0]}
                    timing = paired(fns, seed + t, n=24, warm=4, before=change)
                    d["rows"].append(dict(t=t, seed=seed, mode=mode, timing=timing))
            print("cache/profile", t, flush=True)


if __name__ == "__main__":
    main()
