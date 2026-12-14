"""Test the unmerged stride change as a stage and inside the actual routed layer."""

import argparse
import importlib
import importlib.metadata as md
import json
from functools import partial
from pathlib import Path

import torch

from retest_vllm.common import measure
from router_generated_schedule.data import fp32_oracle
from router_generated_schedule.measure import runfile
from vllm_main_integration.benchmarks.run import model_for, read_inputs
from vllm_main_integration.benchmarks.timing import Timed, gate, paired
from vllm_main_integration.benchmarks.variants import Arm, guarded_default

StrideAlign = importlib.import_module("vllm_main_integration.04_upstream_reuse.stride").StrideAlign


def stages(d, kernels, rounds):
    for t in (1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 64):
        for seed in range(5, 10):
            ids = routes(t, "random", seed)
            bm = 16
            calls = {
                "stock": partial(stock.moe_align_block_size, ids, bm, 64),
                "production_candidate": partial(new, ids, bm, 64),
                **{k: partial(v, ids, bm, 64) for k, v in kernels.items()},
            }
            if t <= 8:
                calls["historical"] = partial(historical, ids, bm)
            gold = calls["stock"]()
            exact = {k: same(fn(), gold) for k, fn in calls.items()}
            if not all(exact.values()):
                raise ValueError((t, seed, exact))
            d["stages"].append(
                dict(t=t, seed=seed, exact=exact, timing=measure(calls, 1235 + seed + t, rounds))
            )
    print("PR stage confirmation complete", flush=True)


def full(a, d, kernels):
    frozen = json.loads(a.frozen.read_text())
    for layer in (0, 8, 15):
        model = model_for(a, layer)
        for t in (2, 8):
            cfg = guarded_default(t)
            for phase in ("decode", "prefill"):
                for group in range(2, 7):
                    step = (group - 2) % 4 + 1
                    states = [
                        read_inputs(a.inputs, phase, t, group, layer, step, alt)
                        for alt in (False, True)
                    ]
                    x = states[0].clone()
                    with model.context(t):
                        A = Arm(model, x, "A", cfg)
                        E = Arm(model, x, "E", cfg)
                        ref = []
                        for state in states:
                            x.copy_(state)
                            logits, p, ids = A.native_route()
                            with E.active():
                                y = E.forward().clone()
                            ref.append((y, fp32_oracle(x, *model.weights[:2], p, ids)))
                        jobs = {}
                        checks = {}
                        for name, tag, tile, override in (
                            ("stock_shipped", "A", cfg, False),
                            ("stock_tuned", "A", frozen[str(t)]["configs"]["A"], True),
                            ("grouped", "E", cfg, True),
                            ("old_builder", "B", cfg, True),
                            ("original", "H", cfg, True),
                            ("pr", "H", cfg, True),
                        ):
                            x.copy_(states[0])
                            arm = Arm(model, x, tag, tile, reuse=kernels.get(name))
                            ctx = partial(arm.active, override=override)
                            job = Timed(arm.forward, ctx)
                            checks[name] = []
                            for state, (y, reference) in zip(states, ref):
                                x.copy_(state)
                                job.output.fill_(float("nan"))
                                job.graph.replay()
                                ck = gate(job.output, y, reference, tag in ("E", "H", "B"))
                                if not ck["passed"]:
                                    raise ValueError((phase, layer, group, name, ck))
                                checks[name].append(ck)
                            jobs[name] = job
                        x.copy_(states[0])
                        timing = paired(jobs, 78 + layer + group + t, a.rounds)
                        d["rows"].append(
                            dict(
                                t=t,
                                layer=layer,
                                phase=phase,
                                group=group,
                                checks=checks,
                                timing=timing,
                            )
                        )
                print("PR full", layer, t, phase, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--overlay", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--stage-only", action="store_true")
    a = p.parse_args()
    package = importlib.import_module("vllm.model_executor.layers.fused_moe")
    site = Path(md.distribution("vllm").locate_file("")).resolve()
    if Path(package.__file__).absolute().parent != site / "vllm/model_executor/layers/fused_moe":
        raise RuntimeError(
            "Run this paired comparison using the stock environment without PYTHONPATH overlay"
        )
    candidate = a.overlay / "vllm/model_executor/layers/fused_moe"
    package.__path__.append(str(candidate))  # Expose only the added Python kernel to the candidate.
    from vllm_main_integration.correctness.schedule_probe import historical, routes, same, stock

    spec = importlib.util.spec_from_file_location(
        "candidate_only_schedule", candidate / "moe_align_block_size.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    new = module.moe_align_block_size
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode(), runfile(a.out, "Unmerged 72289 stride comparison") as out:
        out.update(build=json.loads((a.dir / "build.json").read_text()), stages=[], rows=[])
        k = {"original": StrideAlign(a.dir, False), "pr": StrideAlign(a.dir, True)}
        out["kernel_resources"] = {name: obj.resources for name, obj in k.items()}
        stages(out, k, a.rounds)
        if not a.stage_only:
            full(a, out, k)
