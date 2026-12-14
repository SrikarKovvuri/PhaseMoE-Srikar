"""Profile fixed-tile CUDA Graph replays at both overlap endpoints on one expert bank."""

import argparse
import math
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch

from router_generated_schedule.data import fp32_oracle
from router_generated_schedule.measure import runfile
from vllm_main_integration.benchmarks.overlap import realizer
from vllm_main_integration.benchmarks.profile import capture
from vllm_main_integration.benchmarks.run import PIN, model_for
from vllm_main_integration.benchmarks.timing import Timed, gate
from vllm_main_integration.profiling.summarize import classify
from vllm_main_integration.results.reduce import write

from .arms import Experiment, catalog, routes, synthetic_model, target_x


def summarize(row):
    """Count launches and CTAs from CUPTI. Useful CTAs follow the actual route loads."""
    by_arm = defaultdict(list)
    for sample in row["samples"]:
        by_arm[sample["method"]].append(sample["events"])
    for name, runs in by_arm.items():
        times = defaultdict(list)
        geometry = None
        for events in runs:
            stages = classify(events, name)
            totals = defaultdict(float)
            launch = dict(kernels=sum(e["cat"] == "kernel" for e in events))
            for stage, event in zip(stages, events):
                totals[stage] += event["dur"]
                if stage in ("FC1", "FC2"):
                    fields = event["args"]
                    launch[stage + "_ctas"] = math.prod(fields["grid"])
                    launch[stage + "_regs"] = fields["registers per thread"]
                    launch[stage + "_shared_bytes"] = fields["shared memory"]
            if geometry is not None and geometry != launch:
                raise RuntimeError(f"Unexpected launch variation in {name}")
            geometry = launch
            totals["router"] = totals["projection"] + totals["selection"]
            totals["projections"] = totals["FC1"] + totals["FC2"]
            for stage in ("router", "metadata", "FC1", "FC2", "projections", "other"):
                times[stage].append(totals[stage])

        occ = row["occupancy"]
        useful = occ["direct_tiles"] if name == "direct" else occ["tiles"]
        useful_ctas = useful * math.ceil(2048 / row["tile"]["BLOCK_SIZE_N"])
        if useful_ctas > min(geometry["FC1_ctas"], geometry["FC2_ctas"]):
            raise RuntimeError("Fewer launched CTAs than useful tiles")
        yield dict(
            experts=row["e"],
            tokens=row["t"],
            family=row["family"],
            arm=name,
            trials=len(runs),
            active=occ["active"],
            useful_ctas_per_projection=useful_ctas,
            **geometry,
            **{stage + "_us": median(values) for stage, values in times.items()},
        )


def trace(model, args, family, basis):
    e, t = args.e, args.t
    cfg = catalog(e, t)[0]
    target = routes.routes(e, t, family, args.seed)
    x = target_x(target, basis)
    stock = Experiment(model, x, "A", cfg)
    _, probs, ids = stock.native_route()
    if ids.tolist() != target:
        raise RuntimeError("Native BF16 routing changed the target assignments")
    reference = stock.forward().clone()
    oracle = fp32_oracle(x, *model.weights[:2], probs, ids)
    methods = ["direct", "grouped", "free", "owner"]
    if e == 64:
        methods.append("builder")
    jobs, checks = {}, {}
    for name in methods:
        arm = Experiment(model, x, name, cfg)
        arm.refresh_grouped(ids)
        jobs[name] = Timed(arm.forward, arm.active)
        if name == "owner" and not arm.use_owner:
            raise RuntimeError("Owner fell back during profiler capture")
        checks[name] = gate(jobs[name].output, reference, oracle, False)
        if not checks[name]["passed"]:
            raise RuntimeError(f"Profile numerical failure: {name} {checks[name]}")
    samples = capture({k: job.graph.replay for k, job in jobs.items()}, args.reps)
    return dict(
        e=e,
        t=t,
        family=family,
        seed=args.seed,
        tile=cfg,
        ids=target,
        occupancy=routes.occupancy(target, e, cfg["BLOCK_SIZE_M"]),
        checks=checks,
        samples=samples,
    )


@torch.inference_mode()
def main(args):
    if PIN not in version("vllm"):
        raise RuntimeError("Unexpected vLLM runtime")
    if args.e == 64 and args.snapshot is None:
        raise ValueError("Pass --snapshot for the pretrained E64 block")
    stem = f"profile_e{args.e}_t{args.t}"
    path = args.out / "raw" / (stem + ".json.gz")
    with runfile(path, "implicit grouping CUPTI endpoints") as data:
        model = model_for(args, 0) if args.e == 64 else synthetic_model(args.e)
        data.update(factory=model.describe(), vllm=version("vllm"))
        basis = realizer(model.weights[2])
        with model.context(args.t):
            for family in ("disjoint", "identical"):
                data["rows"].append(trace(model, args, family, basis))
        write(args.out / (stem + ".csv"), [s for row in data["rows"] for s in summarize(row)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e", type=int, required=True, choices=(64, 128, 256))
    parser.add_argument("--t", type=int, required=True, choices=(2, 4, 8))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--out", type=Path, default=Path("implicit_grouping/results"))
    parser.add_argument("--reps", type=int, default=11)
    parser.add_argument("--seed", type=int, default=41703)
    main(parser.parse_args())
