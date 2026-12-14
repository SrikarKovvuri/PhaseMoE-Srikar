"""Replay the historical controlled assignments using full, trained current-main model calls."""

import torch

from retest_vllm.route_controls import records
from router_generated_schedule.data import fp32_oracle
from router_generated_schedule.measure import errors

from .confirmation import occupancy
from .overlap import realizer, target_x
from .run import model_for, route_check
from .timing import Timed, gate, paired
from .variants import Arm, guarded_default


def timed_anchor(case):
    maxima = {"singletons": 16, "cliff": 16, "matched_overlap": 6, "cliff_control": 8}
    return case["family"] == "anchors" or case["level"] in (0, maxima[case["family"]])


def run(a, data):
    model = model_for(a, 0)
    data["factory"] = model.describe()
    w1, w2, gate_weight = model.weights
    basis = realizer(gate_weight)
    cases = [c for seed in range(5, 10) for c in records(seed) if c["family"] != "overlap"]
    for t in sorted({len(c["ids"]) for c in cases}):
        tags = ["A", "G_native"]
        if t == 8:
            tags += ["B", "C_parallel", "D_parallel"]
        cfg = guarded_default(t)
        data.setdefault("stock_configs", {})[str(t)] = cfg
        x = torch.zeros((t, 2048), device="cuda", dtype=torch.bfloat16)
        with model.context(t):
            arms = {n: Arm(model, x, n, cfg) for n in tags}
            jobs = {n: Timed(v.forward, v.active) for n, v in arms.items()}
            for c in (r for r in cases if len(r["ids"]) == t):
                expected = torch.tensor(c["ids"])
                x.copy_(target_x(expected, basis))
                native = arms["A"].native_route()
                if not torch.equal(native[2].cpu(), expected):
                    raise ValueError(("Unrealized target ranks", c))
                jobs["A"].graph.replay()
                stock = jobs["A"].output.clone()
                anchor = timed_anchor(c)
                fp = fp32_oracle(x, w1, w2, native[1], native[2]) if anchor else None
                checks = {}
                for n in tags:
                    jobs[n].output.fill_(float("nan"))
                    jobs[n].graph.replay()
                    out = jobs[n].output
                    exact = n in ("A", "B", "G_native")
                    if anchor:
                        ck = gate(out, stock, fp, exact)
                    else:
                        ck = errors(out, stock)
                        ck["stock_bitwise"] = torch.equal(out, stock)
                        ck["passed"] &= not exact or ck["stock_bitwise"]
                    if n in ("C_parallel", "D_parallel"):
                        ck.update(route_check(arms[n], native))
                        ck["passed"] &= ck["route_pass"]
                    checks[n] = ck
                sample = dict(
                    kind=c["family"],
                    case=c["case"],
                    level=c["level"],
                    group=c["seed"],
                    live_t=t,
                    executed_t=t,
                    layer=0,
                    ids=c["ids"],
                    checks=checks,
                    occupancy=occupancy(native[2], cfg["BLOCK_SIZE_M"]),
                    timed_anchor=anchor,
                )
                if anchor:
                    sample["timing"] = paired(
                        jobs, 4739 + c["seed"] * 257 + t * 17 + c["level"], a.rounds
                    )
                    print("timed matrix", t, c["seed"], c["case"], c["level"], flush=True)
                data["rows"].append(sample)
            print("replayed historical matrices", t, flush=True)
