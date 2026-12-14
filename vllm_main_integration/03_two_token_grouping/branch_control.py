"""Exercise the opt-in vLLM source patch through two real OLMoE model factories."""

import argparse
import hashlib
import os
import subprocess
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from vllm import envs

from retest_vllm.route_controls import records
from router_generated_schedule.data import fp32_oracle
from router_generated_schedule.measure import runfile
from vllm_main_integration.benchmarks.factory import ModelBlock
from vllm_main_integration.benchmarks.overlap import realizer, target_x
from vllm_main_integration.benchmarks.run import model_for
from vllm_main_integration.benchmarks.timing import Timed, gate, paired
from vllm_main_integration.benchmarks.variants import EXPERTS, OPS, Arm, guarded_default


def route_for(seed, overlap):
    return torch.tensor(
        next(r["ids"] for r in records(seed) if r["family"] == "overlap" and r["level"] == overlap)
    )


def observed(arm):
    prepare = EXPERTS._prepare_expert_assignment
    seen = []

    def track(*args, **kwargs):
        desc = prepare(*args, **kwargs)
        seen.append(dict(force=kwargs["force_grouped"], grouped=desc[0] is not None))
        return desc

    with arm.model.context(len(arm.x)), patch.object(EXPERTS, "_prepare_expert_assignment", track):
        arm.forward()
    assert len(seen) == 1
    return seen[0]


@contextmanager
def active(arm):
    with arm.model.context(len(arm.x)), arm.active(override=False):
        yield


@torch.inference_mode()
def run(args, out):
    torch.set_float32_matmul_precision("highest")
    if os.getenv("VLLM_PHASEMOE_GROUP_T2") is not None:
        raise ValueError("Launch the validation with the experimental switch unset.")
    envs.disable_envs_cache()
    assert envs.VLLM_PHASEMOE_GROUP_T2 is False
    stock = model_for(args, 0)
    with patch.dict(os.environ, VLLM_PHASEMOE_GROUP_T2="1"):
        envs.disable_envs_cache()
        assert envs.VLLM_PHASEMOE_GROUP_T2 is True
        branch = ModelBlock(*stock.weights, snapshot=args.snapshot)
    branch.weights = stock.weights
    assert not stock.runner.routed_experts.quant_method.moe_kernel.fused_experts._group_t2
    assert branch.runner.routed_experts.quant_method.moe_kernel.fused_experts._group_t2
    out["modules"] = {}
    out["checkout_head"] = subprocess.check_output(
        ["git", "-C", args.checkout, "rev-parse", "HEAD"], text=True
    ).strip()
    for module in (envs, EXPERTS, OPS):
        file = Path(module.__file__).resolve()
        source = args.checkout / (module.__name__.replace(".", "/") + ".py")
        assert file.read_bytes() == source.read_bytes()
        out["modules"][module.__name__] = dict(
            path=str(file), sha256=hashlib.sha256(file.read_bytes()).hexdigest()
        )
    out["factory"] = branch.describe()
    basis = realizer(stock.weights[2])
    out["fallback"] = []
    for t in (1, 3, 8):
        ids = torch.arange(8).repeat(t, 1)
        x = target_x(ids, basis)
        with stock.context(t):
            a = Arm(stock, x, "A", guarded_default(t))
            b = Arm(branch, x, "A", guarded_default(t))
            before, after = observed(a), observed(b)
            assert before == after == dict(force=False, grouped=t > 2)
            direct = a.forward().clone()
            with branch.context(t):
                assert torch.equal(direct, b.forward())
            out["fallback"].append(dict(t=t, stock=before, patch=after, bitwise=True))
    for overlap in (0, 8):
        for seed in range(5, 10):
            ids = [route_for(i, overlap) for i in (seed, seed + 9)]
            states = [target_x(k, basis) for k in ids]
            x = states[0].clone()
            with stock.context(2):
                cfg = guarded_default(2)
                a, e, b = (
                    Arm(m, x, tag, cfg) for m, tag in ((stock, "A"), (stock, "E"), (branch, "A"))
                )
                before, after = observed(a), observed(b)
                assert before == dict(force=False, grouped=False)
                assert after == dict(force=True, grouped=True)
                jobs = {
                    name: Timed(arm.forward, partial(active, arm))
                    for name, arm in (("stock", a), ("branch", b), ("harness_E", e))
                }
                checked = []
                for state, target in zip(states, ids):
                    x.copy_(state)
                    la, pa, ia = a.native_route()
                    lb, pb, ib = b.native_route()
                    assert torch.equal(ia.cpu(), target) and torch.equal(ia, ib)
                    assert torch.equal(la, lb) and torch.equal(pa, pb)
                    ref = fp32_oracle(x, *stock.weights[:2], pa, ia)
                    native = a.forward().clone()
                    with e.active(override=False):
                        grouped = e.forward().clone()
                    for name, job in jobs.items():
                        job.output.fill_(float("nan"))
                        job.graph.replay()
                        ck = gate(job.output, native if name == "stock" else grouped, ref, True)
                        assert ck["passed"] and ck["bitwise"]
                        checked.append(
                            dict(
                                arm=name, against_native=gate(job.output, native, ref, False), **ck
                            )
                        )
                        assert checked[-1]["against_native"]["passed"]
                x.copy_(states[0])
                out["rows"].append(
                    dict(
                        seed=seed,
                        overlap=overlap,
                        original=before,
                        branch=after,
                        checks=checked,
                        timing=paired(jobs, 8347 + seed, args.rounds),
                    )
                )
        print("native grouped branch", overlap, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=50)
    args = p.parse_args()
    with runfile(args.out, "Default-off source-patched native two-token grouping") as data:
        run(args, data)
