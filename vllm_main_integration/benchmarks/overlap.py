"""Force known top-eight overlaps through the trained projection, without injecting routing IDs."""

import importlib
from functools import cache
from statistics import median

import torch

from retest_vllm.route_controls import records
from router_generated_schedule.data import fp32_oracle

from .run import model_for, route_check
from .timing import Timed, gate, paired
from .variants import Arm, guarded_default


@cache
def adaptive_impl():
    schedule = importlib.import_module("retest_vllm.01_direct_grouped.adaptive").schedule
    reader = importlib.import_module(
        "vllm_main_integration.03_two_token_grouping.adaptive_reader"
    ).build_adaptive()
    # Frozen in the historical experiment, before viewing these results.
    return schedule, reader, 510


def realizer(w):
    # Rank-64 fit outside timing. Casting text-independent synthetic X to BF16 shifts logits.
    # Verify every target rank on actual native BF16 projection after conversion.
    a = w.double().cpu()
    return torch.linalg.solve(a @ a.T, a)


def target_x(ids, basis, level=1.0):
    logits = torch.full((len(ids), 64), -2.0, dtype=torch.float64)
    ranked = (torch.arange(8, 0, -1, dtype=torch.float64) / 4 + 1).expand(len(ids), -1)
    logits.scatter_(1, ids.cpu().long(), ranked)
    return (level * logits @ basis).bfloat16().cuda()


def run(a, data):
    model = model_for(a, 0)
    data["factory"] = model.describe()
    weights = model.weights
    basis = realizer(weights[2])
    if a.phase == "stress":
        for t in (1, 2, 3, 4, 5, 6, 7, 8):
            cfg = guarded_default(t)
            ref = torch.Generator().manual_seed(970 + t)
            order = torch.randperm(64, generator=ref)
            ids = order.repeat((t + 7) // 8).reshape(-1, 8)[:t]
            real = target_x(ids, basis)
            near = torch.zeros(t, 64, dtype=torch.float64)
            near[:, :9] = 1
            near[:, 7] += 1e-5
            vals = {
                "ties": torch.zeros_like(real),
                "near_tie": (near @ basis).bfloat16().cuda(),
                "extreme_positive": real * 40,
                "extreme_negative": -real * 40,
                "random": torch.randn((t, 2048), generator=ref, dtype=torch.bfloat16).cuda(),
            }
            with model.context(t):
                for kind, x in vals.items():
                    arm = Arm(model, x, "A", cfg)
                    truth = arm.native_route()
                    for tag in ("C", "D", "C_parallel", "D_parallel"):
                        candidate = Arm(model, x, tag, cfg)
                        ck = route_check(candidate, truth)
                        data["rows"].append(
                            dict(
                                layer=0,
                                kind=kind,
                                live_t=t,
                                executed_t=t,
                                tag=tag,
                                check=ck,
                                eligible=bool(t != 1 and ck["route_pass"]),
                            )
                        )
        return
    cfg = guarded_default(2)
    with model.context(2):
        for seed in range(5, 20):
            for rec in records(seed):
                if rec["family"] != "overlap":
                    continue
                ids = torch.tensor(rec["ids"])
                x = target_x(ids, basis)
                stock = Arm(model, x, "A", cfg)
                native_logits, p, i = stock.native_route()
                if not torch.equal(ids, i.cpu()):
                    raise AssertionError(
                        "Requested overlap did not survive actual trained BF16 projection."
                    )
                with stock.active():
                    gold = stock.forward().clone()
                oracle = fp32_oracle(x, *weights[:2], p, i)
                jobs = {}
                checks = {}
                for tag in (
                    "A",
                    "direct",
                    "E",
                    "B",
                    "C",
                    "D",
                    "F",
                    "G",
                    "policy",
                    "policy_group",
                    "policy_direct",
                ):
                    arm = Arm(
                        model,
                        x,
                        tag,
                        cfg,
                        adaptive=adaptive_impl() if tag.startswith("policy") else None,
                    )
                    jobs[tag] = Timed(arm.forward, arm.active)
                    ck = gate(jobs[tag].output, gold, oracle, False)
                    if tag in ("C", "D"):
                        ck.update(route_check(arm, (native_logits, p, i)))
                        ck["passed"] &= ck["route_pass"]
                    checks[tag] = ck
                timing = paired(jobs, 6253 + seed * 19 + rec["level"], a.rounds if seed < 10 else 7)
                samples = timing["samples_us"]
                oracle_choice = min(
                    ("direct", "E", "B"), key=lambda k: median(samples[k + "/graph"]["event"])
                )
                data["rows"].append(
                    dict(
                        kind="synthetic_realized_overlap",
                        seed=seed,
                        group=seed,
                        layer=0,
                        live_t=2,
                        executed_t=2,
                        ids=ids.tolist(),
                        level=rec["level"],
                        config=cfg,
                        checks=checks,
                        timing=timing,
                        oracle_choice=oracle_choice,
                    )
                )
            print("finished overlap seed", seed, flush=True)
