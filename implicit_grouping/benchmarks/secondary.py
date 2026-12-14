"""Follow-ups at frozen geometry, using the same native model, checks and timing."""

import argparse
import gc
import json
from importlib.metadata import version
from pathlib import Path

import torch

from router_generated_schedule.measure import runfile
from vllm_main_integration.benchmarks.overlap import realizer
from vllm_main_integration.benchmarks.run import model_for
from vllm_main_integration.environment.verify import VERSION

from .arms import owner, routes, synthetic_model
from .ownership import audit_warps
from .run import HELD, HERE, generated, real_states, record


def specs(a):
    label = "e128_t4" if a.phase == "warp4" else "real"
    if a.phase == "uniform":
        label = f"e{a.e}_t{a.e // 32}"
    search = json.loads((a.out / f"frozen_{label}.json").read_text())
    frozen = search["configs"]
    # Reproduce the matched experiment even when the new independent search
    # chooses different geometries, as happened during the power-period repeat.
    cfg = dict(
        BLOCK_SIZE_M=16,
        BLOCK_SIZE_N=64,
        BLOCK_SIZE_K=64,
        GROUP_SIZE_M=1,
        SPLIT_K=1,
        num_warps=4,
        num_stages=2,
    )
    if cfg not in search["catalog"]:
        raise ValueError("The matched SM89 probe needs the original 16x64x64 tile in the catalog")
    jobs = {"shipped": ("A", None), **{"tuned_" + k: (k, cfg) for k in frozen}}
    jobs["owner_tile_free"] = ("free", cfg)
    if a.phase in ("warp4", "matched"):
        jobs["warp"] = ("warp", cfg)
    if a.phase == "router":
        jobs.update({k: (k, cfg) for k in ("parallel_direct", "parallel_owner", "C_parallel")})
    return jobs


def router(a, data, jobs):
    for layer in (0, 8, 15):
        model = model_for(a, layer)
        data["factory"] = model.describe()
        for cohort in ("templated", "varied"):
            for kind in ("decode", "prefill"):
                for g in range(2, 7):
                    states = real_states(cohort, kind, g, layer)
                    record(
                        data,
                        model,
                        states,
                        jobs,
                        8782 + layer * 101 + g,
                        a.rounds,
                        cohort + "_" + kind,
                        g,
                        layer,
                    )
        del model
        gc.collect()


@torch.inference_mode()
def main(a):
    if version("vllm") != VERSION:
        raise RuntimeError("Expected verified main wheel")
    jobs = specs(a)
    label = f"uniform_e{a.e}" if a.phase == "uniform" else a.phase
    with runfile(a.out / "raw" / (label + ".json.gz"), "secondary " + a.phase) as data:
        data["vllm"] = VERSION
        if a.phase == "router":
            router(a, data, jobs)
            return
        if a.phase == "uniform":
            e, t = a.e, a.e // 32
            model = synthetic_model(e)
            groups, families = range(301, 326), ["uniform"]
        elif a.phase == "matched":
            e, t = 64, 2
            model = model_for(a, 0)
            groups, families = range(5, 10), [f"overlap_{i}" for i in range(9)]
        else:
            e, t = 128, 4
            model = synthetic_model(e)
            groups, families = HELD, routes.families(e, t)
        data["factory"] = model.describe()
        basis = realizer(model.weights[2])
        for g in groups:
            for j, kind in enumerate(families):
                states, expected = generated(e, t, kind, g, basis)
                record(
                    data,
                    model,
                    states,
                    jobs,
                    13139 + 41 * g + j,
                    a.rounds,
                    kind,
                    g,
                    expected=expected,
                )
        if "warp" in jobs:
            data["timed_ptx"] = audit_warps(owner.reader(t, True), t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["matched", "warp4", "router", "uniform"])
    p.add_argument("--e", type=int, default=64, choices=[64, 128, 256])
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--rounds", type=int, default=50)
    main(p.parse_args())
