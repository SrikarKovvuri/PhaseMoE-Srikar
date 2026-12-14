"""Untimed checks on both graph inputs, including the factory's actual projection buffers."""

from contextlib import ExitStack
from functools import partial

import torch

from router_generated_schedule.data import fingerprint, fp32_oracle
from router_generated_schedule.measure import errors
from src.phasemoe.reference import ExpertWeights, moe_torch
from src.phasemoe.routing import Routing
from vllm_main_integration.benchmarks.run import route_check
from vllm_main_integration.benchmarks.timing import Timed, gate, paired
from vllm_main_integration.benchmarks.variants import CUSTOM, EXPERTS, replace

from .arms import Experiment, catalog, dispatch, routes


def inspect_call(arm, ctx):
    """Observe actual router outputs, poison each destination and snapshot before reuse."""
    projections, selection = [], []
    with ctx(), ExitStack() as stack:
        invoke = EXPERTS.invoke_fused_moe_triton_kernel
        select = arm.router.select_experts

        def probe(*args, **kwargs):
            c = args[2]
            c.fill_(float("nan"))
            invoke(*args, **kwargs)
            projections.append(c.clone())

        def observe(*args, **kwargs):
            p, ids = select(*args, **kwargs)
            selection.extend((p.clone(), ids.clone()))
            return p, ids

        replace(stack, EXPERTS, "invoke_fused_moe_triton_kernel", probe)
        replace(stack, arm.router, "select_experts", observe)
        result = arm.forward().clone()
    if len(projections) != 2 or len(selection) != 2:
        raise AssertionError("Expected one gate and two expert calls")
    return result, selection, projections


def references(model, x, states, base):
    w1, w2, _ = model.weights
    gw, uw = w1.chunk(2, dim=1)
    weights = ExpertWeights(gw.mT, uw.mT, w2.mT)
    ref = Experiment(model, x, "A", base)
    refs = []
    for state in states:
        x.copy_(state)
        logits, p, ids = ref.native_route()
        gold, path = dispatch(ref)
        fp = fp32_oracle(x, w1, w2, p, ids)
        staged = moe_torch(x, weights, Routing(ids, p, len(w1)))
        refs.append((logits, p, ids, gold, fp, staged, path))
    return refs


def measure(model, states, specs, seed, rounds, expected=None):
    """Caller enters the model context. Rotate inputs outside timing and time input zero."""
    x = states[0].clone()
    e, t = len(model.weights[0]), len(x)
    base = catalog(e, t)[0]
    refs = references(model, x, states, base)
    ids = [r[2].tolist() for r in refs]
    if expected is not None and ids != expected:
        raise AssertionError(("Route realization failed", ids, expected))
    obs = [routes.occupancy(i, e, base["BLOCK_SIZE_M"]) for i in ids]
    jobs, checks, matches = {}, {}, {}
    for name, (tag, cfg) in specs.items():
        arm = Experiment(model, x, tag, cfg or base)
        ctx = partial(arm.active, override=cfg is not None)
        x.copy_(states[0])
        arm.refresh_grouped(refs[0][2])
        job = Timed(arm.forward, ctx)
        jobs[name] = job
        checks[name] = []
        for index, (state, ref) in enumerate(zip(states, refs)):
            logits, p, slots, stock, fp, staged, _ = ref
            x.copy_(state)
            arm.refresh_grouped(slots)
            eager, (probs, chosen), proj = inspect_call(arm, ctx)
            job.output.fill_(float("nan"))
            job.graph.replay()
            ck = gate(job.output, stock, fp, False)
            ck["historical"] = errors(job.output, staged)
            ck["replay_bitwise"] = torch.equal(job.output, eager)
            ck["exact_ids"] = torch.equal(chosen, slots)
            ck["exact_probs"] = torch.equal(p, probs)
            ck["passed"] &= ck["replay_bitwise"] and ck["exact_ids"] and ck["historical"]["passed"]
            if arm.tag in CUSTOM:
                ck.update(route_check(arm, (logits, p, slots)))
                ck["passed"] &= ck["route_pass"] and torch.allclose(p, probs, rtol=2e-5, atol=2e-6)
            else:
                ck["passed"] &= ck["exact_probs"]
            if tag in ("owner", "warp", "builder", "free", "parallel_owner"):
                comparator = "C_parallel" if tag == "parallel_owner" else "grouped"
                key = (index, comparator, tuple(sorted(arm.cfg.items())))
                if key not in matches:
                    native = Experiment(model, x, comparator, arm.cfg)
                    matches[key] = inspect_call(native, native.active)
                gold, _, native_proj = matches[key]
                ck["projection_bitwise"] = [torch.equal(a, b) for a, b in zip(proj, native_proj)]
                ck["grouped_bitwise"] = torch.equal(gold, job.output)
                ck["passed"] &= all(ck["projection_bitwise"]) and ck["grouped_bitwise"]
                if tag in ("owner", "warp", "parallel_owner") and not arm.use_owner:
                    raise AssertionError("Owner silently fell back")
            if not ck["passed"]:
                print("FAILED", name, index, ck, flush=True)
            checks[name].append(ck)
        x.copy_(states[0])
        arm.refresh_grouped(refs[0][2])
    timing = paired(jobs, seed, rounds, eager=False)
    return dict(
        experts=e,
        tokens=t,
        path=refs[0][-1],
        ids=ids,
        occupancy=obs,
        inputs=[fingerprint(s) for s in states],
        probs=[r[1].tolist() for r in refs],
        specs=specs,
        checks=checks,
        timing=timing,
    )
