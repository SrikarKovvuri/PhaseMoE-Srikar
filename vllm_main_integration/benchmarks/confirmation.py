"""Held-out confirmation, shape controls and CPU-independent ordered-route validation."""

import gc
import json
from functools import partial

import torch

from router_generated_schedule.data import fingerprint, fp32_oracle
from router_generated_schedule.measure import errors
from router_generated_schedule.schedule_oracle import check_grouped
from src.phasemoe.reference import ExpertWeights, moe_torch
from src.phasemoe.routing import Routing

from .run import CANDIDATES, SHAPES, model_for, read_inputs, route_check
from .timing import Timed, gate, paired
from .variants import CUSTOM, Arm, grouped, guarded_default


def occupancy(ids, bm):
    rows = ids.cpu().tolist()
    loads = torch.bincount(ids.long().flatten(), minlength=64).cpu().tolist()
    tiles = sum((n + bm - 1) // bm for n in loads)
    overlaps = [len(set(a) & set(b)) for i, a in enumerate(rows) for b in rows[:i]]
    return dict(
        active=sum(n > 0 for n in loads),
        singletons=loads.count(1),
        loads=loads,
        pair_overlap=overlaps,
        tiles=tiles,
        pad_fraction=1 - ids.numel() / (tiles * bm),
    )


def states_for(a, kind, t, group, layer, step):
    if kind == "shape" and t > 8:
        # Eight captured positions per request; T128 replays the 64 real rows twice.
        unique = min(t, 64)
        rows = [
            read_inputs(a.inputs, "prefill", unique, group, layer, 1, alt) for alt in (False, True)
        ]
        return [x.repeat((t + unique - 1) // unique, 1)[:t].contiguous() for x in rows]
    return [
        read_inputs(a.inputs, "decode" if kind == "shape" else kind, t, group, layer, step, alt)
        for alt in (False, True)
    ]


def confirm_case(a, model, states, kind, layer, group, step, cfgs, live, shape=False):
    x = states[0].clone()
    t = len(x)
    base = guarded_default(t)
    specs = {"A": ("A", base), "A_shipped": ("A", None), "passthrough": ("passthrough", base)}
    if not shape:
        specs.update({n: (n, base) for n in CANDIDATES if n != "A"})
        specs.update(
            {n: (n, base) for n in ("custom_native", "free_schedule", "free_select", "free_all")}
        )
        if t == 2:
            specs.update(
                {
                    n: (n, base)
                    for n in ("direct", "custom_direct", "policy", "policy_group", "policy_direct")
                }
            )
        specs.update({"tuned_" + n: (n, cfg) for n, cfg in cfgs.items()})
    else:
        specs["G_native"] = ("G_native", base)
        specs["free_schedule"] = ("free_schedule", base)
        specs["free_select"] = ("free_select", base)
        specs["free_all"] = ("free_all", base)
        if 2 <= t <= 8:
            for n in ("B", "C", "D", "E", "F", "G"):
                specs[n] = (n, base)
    if a.phase == "external":
        keep = {
            "A",
            "A_shipped",
            "tuned_A",
            "B",
            "tuned_B",
            "tuned_D",
            "tuned_D_parallel",
            "C_parallel",
            "D_parallel",
            "E",
            "G_native",
            "C",
            "D",
            "F",
            "custom_native",
            "free_schedule",
            "free_select",
            "free_all",
            "policy",
            "policy_group",
            "policy_direct",
            "direct",
        }
        specs = {name: value for name, value in specs.items() if name in keep}
    jobs, checks, builds = {}, {}, {}
    refs = []
    with model.context(t):
        refarm = Arm(model, x, "A", base)
        for state in states:
            x.copy_(state)
            logits, p, ids = refarm.native_route()
            stock = refarm.forward().clone()
            fp = fp32_oracle(x, *model.weights[:2], p, ids)
            gate_w, up_w = model.weights[0].chunk(2, dim=1)
            historical = moe_torch(
                x,
                ExpertWeights(
                    gate_w.transpose(1, 2), up_w.transpose(1, 2), model.weights[1].transpose(1, 2)
                ),
                Routing(ids, p, 64),
            )
            refs.append((logits, p, ids, stock, fp, historical))
        for name, (tag, cfg) in specs.items():
            x.copy_(states[0])
            adaptive = None
            if tag.startswith("policy"):
                from .overlap import adaptive_impl

                adaptive = adaptive_impl()
            arm = Arm(model, x, tag, cfg or base, adaptive=adaptive)
            arm.refresh()
            ctx = partial(arm.active, override=cfg is not None)
            timed = Timed(arm.forward, ctx)
            jobs[name] = timed
            builds[name] = timed.warmup_capture_s
            checks[name] = []
            for state, (logits, p, ids, stock, fp, historical) in zip(states, refs):
                x.copy_(state)
                arm.refresh()
                with ctx():
                    eager = arm.forward().clone()
                timed.output.fill_(float("nan"))
                timed.graph.replay()
                same = torch.equal(eager, timed.output)
                # Grouping can change arithmetic vs stock direct. Check against same grouped
                # native geometry for metadata-only interventions (including independently tuned).
                compare = stock
                requires_equal = tag in {"A", "passthrough", "B", "F", "G", "G_native"}
                if requires_equal:
                    comparator = "E" if tag in {"B", "F", "G"} else "A"
                    matched = Arm(model, x, comparator, cfg or base)
                    with matched.active(override=cfg is not None):
                        compare = matched.forward().clone()
                ck = gate(timed.output, compare, fp, requires_equal)
                ck.update(replay_bitwise=same, stock_bitwise=torch.equal(stock, timed.output))
                ck["historical_staged"] = errors(timed.output, historical)
                ck["passed"] &= same and ck["historical_staged"]["passed"]
                if tag in CUSTOM:
                    ck.update(route_check(arm, (logits, p, ids)))
                    ck["passed"] &= ck["route_pass"]
                if tag in {"B", "F", "G"}:
                    with arm.active():
                        desc = arm.prepare(ids, arm.cfg, t, 8, 64, None)
                    check_grouped(
                        ids.cpu().numpy(), *(b.cpu().numpy() for b in desc), arm.cfg["BLOCK_SIZE_M"]
                    )
                    gold = grouped(ids, arm.cfg)
                    count = int(gold[2].item())
                    nt = count // arm.cfg["BLOCK_SIZE_M"]
                    ck.update(
                        exact_live_rows=torch.equal(gold[0][:count], desc[0][:count]),
                        exact_live_owners=torch.equal(gold[1][:nt], desc[1][:nt]),
                        exact_padded=torch.equal(gold[2], desc[2]),
                    )
                checks[name].append(ck)
            x.copy_(states[0])
            arm.refresh()
        timing = paired(jobs, 1501 + layer * 100 + group * 13 + t, a.rounds)
    live_prefix = {}
    if kind == "shape_padded":
        for name in ("A", "G_native"):
            records = []
            for state in states:
                with model.context(live):
                    only = Arm(model, state[:live].contiguous(), name, guarded_default(live))
                    ll, lp, li = only.native_route()
                    with only.active():
                        live_out = only.forward().clone()
                with model.context(t):
                    padded = Arm(model, state, name, base)
                    pl, pp, pi = padded.native_route()
                    with padded.active():
                        padded_out = padded.forward().clone()
                err = errors(padded_out[:live], live_out)
                same_slots = torch.equal(li, pi[:live])
                prob_close = torch.allclose(lp, pp[:live], rtol=2e-5, atol=2e-6)
                records.append(
                    dict(
                        ordered_slots_exact=same_slots,
                        probability_close=prob_close,
                        probability_max_abs=float((lp - pp[:live]).abs().max()),
                        logits_max_abs=float((ll.float() - pl[:live].float()).abs().max()),
                        live_output=err,
                        bitwise_output=torch.equal(padded_out[:live], live_out),
                        max_padded_output=float(padded_out[live:].abs().max()),
                        passed=err["passed"] and same_slots and prob_close,
                    )
                )
            live_prefix[name] = records
    return dict(
        live_prefix=live_prefix,
        kind="external_" + kind if a.phase == "external" else kind,
        layer=layer,
        group=group,
        step=step,
        live_t=live,
        executed_t=t,
        config=base,
        arm_configs={n: cfg for n, (_, cfg) in specs.items()},
        x_sha=[fingerprint(s) for s in states],
        occupancy=occupancy(refs[0][2][:live], base["BLOCK_SIZE_M"]),
        ids=refs[0][2].tolist(),
        checks=checks,
        first_call_and_capture_s=builds,
        timing=timing,
    )


def evaluate(a, data):
    if a.phase in ("stress", "overlap"):
        from .overlap import run

        return run(a, data)
    if a.phase == "cache":
        raise ValueError("Cache sensitivity is part of benchmarks.profile")
    frozen = json.loads((a.out / "frozen.json").read_text())
    for layer in a.layers if a.phase in {"confirm", "external"} else [0]:
        model = model_for(a, layer)
        data["factory"] = model.describe()
        sizes = sorted(model.cfg.compilation_config.cudagraph_capture_sizes)
        data["serving_capture_sizes"] = sizes
        if a.phase in {"confirm", "external"}:
            if layer == 0 and a.phase == "confirm":
                from .prior_t1 import replay

                data["prior_t1_disqualification"] = replay(model)
                with (a.out / "prior_t1_disqualification.json").open("w") as f:
                    json.dump(data["prior_t1_disqualification"], f, indent=2)
            for count in (2, 8):
                with model.context(count):
                    for group_id in range(2, 7):
                        for step_id in range(1, 5):
                            probe = read_inputs(a.inputs, "decode", count, group_id, layer, step_id)
                            geometry = guarded_default(count)
                            ids = Arm(model, probe, "A", geometry).native_route()[2]
                            data.setdefault("route_census", []).append(
                                dict(
                                    kind="decode",
                                    layer=layer,
                                    group=group_id,
                                    step=step_id,
                                    live_t=count,
                                    ids=ids.tolist(),
                                    occupancy=occupancy(ids, geometry["BLOCK_SIZE_M"]),
                                )
                            )
            cases = [
                (kind, t, g) for t in (2, 8) for kind in ("decode", "prefill") for g in range(2, 7)
            ]
            if layer == 0 and a.phase == "confirm":
                cases += [
                    (k, t, g)
                    for k in ("old_decode", "old_mixed_decode", "old_prefill", "prior_decode")
                    for t in ((8,) if k == "old_mixed_decode" else (2, 8))
                    for g in range(2, 7)
                ]
        elif a.phase == "clock":
            # Same method set, permutations, requests, layer, steps and round count as primary.
            cases = [("decode", t, g) for t in (2, 8) for g in range(2, 7)]
        else:
            cases = [("shape", t, g) for t in SHAPES for g in range(2, 7)]
        for kind, t, group in cases:
            step = 1 + (group - 2) % 4
            states = states_for(a, kind, t, group, layer, step)
            cfgs = frozen.get(str(t), {}).get("configs", {})
            data["rows"].append(
                confirm_case(a, model, states, kind, layer, group, step, cfgs, t, kind == "shape")
            )
            failed = [
                (name, i)
                for name, values in data["rows"][-1]["checks"].items()
                for i, value in enumerate(values)
                if not value["passed"]
            ]
            if failed:
                print("numeric gate failed", kind, t, layer, group, failed, flush=True)
            if kind == "shape" and group == 2:
                padded = next((s for s in sizes if s >= t), t)
                if padded > t:
                    extra = [torch.nn.functional.pad(st, (0, 0, 0, padded - t)) for st in states]
                    data["rows"].append(
                        confirm_case(
                            a, model, extra, "shape_padded", layer, group, step, {}, t, True
                        )
                    )
            print(kind, t, layer, group, flush=True)
        del model
        gc.collect()
