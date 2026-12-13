"""Two-token native dispatch, forced policies and resident-weight owner control."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

import torch

from retest_vllm import common
from retest_vllm.route_controls import records
from router_generated_schedule import native
from router_generated_schedule.arms import Arm
from router_generated_schedule.data import fp32_oracle
from router_generated_schedule.measure import errors, graph, paired, reference, runfile
from router_generated_schedule.schedule_oracle import check_grouped
from router_generated_schedule.train import catalog

from .adaptive import schedule
from .owner import build_owner

HERE = Path(__file__).resolve().parent


def direct(ids, cfg):
    return (
        None,
        ids.view(-1),
        torch.full((1,), ids.numel() * cfg["BLOCK_SIZE_M"], dtype=torch.int32, device=ids.device),
    )


def expert(x, w, p, ids, cfg, policy, owner):
    if policy == "stock":
        return native.experts(x, *w[:2], p, ids, cfg)
    if policy == "group":
        a = native.prepare_assignment(ids, cfg, grouped=True)
    elif policy in ("rule", "rule_direct", "rule_group"):
        mask = {"rule": owner.rule_mask, "rule_direct": 0, "rule_group": 511}[policy]
        a = schedule(ids, cfg, mask)
        return native.experts(x, *w[:2], p, ids, cfg, "prepared", a, invoke=owner.adaptive)
    else:
        a = direct(ids, cfg)
    return native.experts(
        x, *w[:2], p, ids, cfg, "prepared", a, invoke=owner.owner if policy == "owner" else None
    )


def full(x, w, cfg, router, policy, owner):
    if router == "native":

        def call():
            p, i = native.select(x, native.project(x, w[2]))
            return expert(x, w, p, i, cfg, policy, owner)
    elif policy == "group_fused":
        call = Arm(x, *w, "D_group", cfg).full
    else:
        arm = Arm(x, *w, "C", cfg)

        def call():
            _, p, i, _ = arm.producer(prepare=False)
            return expert(x, w, p, i, cfg, policy, owner)

    return call


def timed_checked(calls, states, change, golds, seed, rounds):
    """Replay changed inputs, poisoning the retained output, then time the first input."""
    checks, fns = {}, {}
    for name, fn in calls.items():
        change(states[0])
        g, out = graph(fn)
        checks[name] = []
        for state, gold in zip(states, golds):
            change(state)
            eager = fn()
            out.fill_(float("nan"))
            g.replay()
            re, rn = errors(out, gold[0]), errors(out, gold[1])
            eq = torch.equal(eager, out)
            checks[name].append(
                dict(
                    passed=eq and re["passed"] and rn["passed"],
                    ref=re,
                    native=rn,
                    eager_graph_bitwise=eq,
                    native_bitwise=torch.equal(out, gold[1]),
                )
            )
        fns[name + "/eager"], fns[name + "/graph"] = fn, g.replay
    change(states[0])
    return checks, paired(fns, seed, n=rounds, warm=3)


def route_checks(x, w, cfg):
    _, p, i, _, _ = reference(x, w)
    r = {}
    for meth in ("C", "C_parallel", "D_group"):
        arm = Arm(x, *w, meth, cfg)
        gold = native.project(x, w[2])
        logits, q, j, a = arm.producer(prepare=True, diagnostic=True)
        if a[0] is not None:
            check_grouped(j.cpu().numpy(), *(b.cpu().numpy() for b in a), cfg["BLOCK_SIZE_M"])
        else:
            assert (
                torch.equal(a[1].view_as(j), j) and a[2].item() == j.numel() * cfg["BLOCK_SIZE_M"]
            )
        exact = torch.equal(i, j)
        pc = torch.allclose(p, q, rtol=2e-5, atol=2e-6)
        lc = torch.allclose(gold.float(), logits.float(), rtol=0.03, atol=0.02)
        r[meth] = dict(
            passed=exact and pc and lc,
            exact_ids=exact,
            probabilities=pc,
            logits=lc,
            probability_max_abs=float((p - q).abs().max()),
        )
    return r


def counts(i):
    return len(set(i[0]).intersection(i[1]))


def diagnostic(a, w, cfg, owner, data):
    x = common.load_real("old_decode", 2, 0)
    rng = torch.Generator(device="cuda").manual_seed(14101)
    p = torch.randn(2, 64, generator=rng, device="cuda").softmax(-1).topk(8).values.contiguous()
    ids = p.new_empty(p.shape, dtype=torch.int32)
    calls = {
        k: (lambda k=k: expert(x, w, p, ids, cfg, k, owner))
        for k in ("stock", "direct", "group", "owner")
    }
    graphs = {}
    dev = {o: {name: [] for name in ("direct", "group")} for o in range(9)}
    for seed in range(20):
        for rec in records(seed):
            if rec["family"] != "overlap":
                continue
            ids.copy_(torch.tensor(rec["ids"], dtype=torch.int32, device="cuda"))
            if not graphs:
                graphs = {k: graph(fn) for k, fn in calls.items()}
            g0 = calls["stock"]().clone()
            g1 = fp32_oracle(x, *w[:2], p, ids)
            check_grouped(
                ids.cpu().numpy(),
                *(v.cpu().numpy() for v in native.prepare_assignment(ids, cfg, grouped=True)),
                cfg["BLOCK_SIZE_M"],
            )
            cs, fs = {}, {}
            for k, fn in calls.items():
                g, out = graphs[k]
                eager = fn()
                out.fill_(float("nan"))
                g.replay()
                err, eno = errors(out, g1), errors(out, g0)
                cs[k] = dict(
                    passed=bool(err["passed"] and eno["passed"] and torch.equal(out, eager)),
                    fp32=err,
                    native=eno,
                    native_bitwise=torch.equal(out, g0),
                )
                fs[k + "/eager"], fs[k + "/graph"] = fn, g.replay
            rounds = a.rounds if 5 <= seed <= 9 else a.screen
            timing = paired(fs, 991 + 87 * seed + rec["level"], n=rounds, warm=2)
            data["rows"].append(dict(kind="synthetic", **rec, checks=cs, timing=timing))
            if seed < 5:
                for k in ("direct", "group"):
                    dev[rec["level"]][k].append(median(timing["samples_us"][k + "/graph"]["event"]))
        print("T2 diagnostic seed", seed, flush=True)
    return {str(o): min(v, key=lambda k: median(v[k])) for o, v in dev.items()}


SPECS = {
    "N0": ("native", "stock"),
    "N_direct": ("native", "direct"),
    "NX": ("native", "group"),
    "N_owner": ("native", "owner"),
    "N_rule": ("native", "rule"),
    "F0": ("fused", "direct"),
    "F_group_separate": ("fused", "group"),
    "F_owner": ("fused", "owner"),
    "FX": ("fused", "group_fused"),
}


def train(a, w, owner, data):
    tiles = catalog(2)
    scores = {k: [[] for _ in tiles] for k in SPECS}
    for g in (0, 1):
        kind = ("prefill", "decode")[g]
        x = common.load_real(kind, 2, g, step=1)
        for name, (prod, path) in SPECS.items():
            functions = {
                str(i): graph(full(x, w, cfg, prod, path, owner))[0].replay
                for i, cfg in enumerate(tiles)
            }
            tm = paired(functions, 2781 + g, n=11, warm=3)
            times = [median(tm["samples_us"][str(i)]["event"]) for i in range(len(tiles))]
            for i, t in enumerate(times):
                scores[name][i].append(t / min(times))
            data["rows"].append(dict(kind="train", group=g, method=name, timing=tm))
    choices = {
        k: tiles[min(range(len(tiles)), key=lambda i: mean(v[i]))] for k, v in scores.items()
    }
    scores = {k: [] for k in SPECS}
    invalid = set()
    for g, kind in ((0, "prefill"), (1, "decode")):
        x = common.load_real(kind, 2, g)
        truth = reference(x, w)
        routes = route_checks(x, w, choices["NX"])
        calls, checks = {}, {}
        for k, spec in SPECS.items():
            gk, y = graph(full(x, w, choices[k], *spec, owner))
            gk.replay()
            correct = errors(y, truth[3])["passed"] and errors(y, truth[4])["passed"]
            if k.startswith("F"):
                correct = correct and routes["D_group" if k == "FX" else "C"]["passed"]
            checks[k] = correct
            if not correct:
                invalid.add(k)
            calls[k] = gk.replay
        timing = paired(calls, 12309 + g, n=50, warm=3)
        for k in SPECS:
            samples = timing["samples_us"]
            scores[k].append(
                median(t / s for t, s in zip(samples[k]["event"], samples["N0"]["event"]))
            )
        data["rows"].append(dict(kind="selection", group=g, checks=checks, timing=timing))
    candidates = ("NX", "N_owner", "N_rule", "F_group_separate", "F_owner", "FX")
    data["selected"] = min(
        (k for k in candidates if k not in invalid), key=lambda k: mean(scores[k])
    )
    return choices


def run_real(a, layer, w, cfg, owner, tuned, data):
    for kind in (["old_decode", "old_prefill"] if layer == 0 else []) + ["decode", "prefill"]:
        for g in range(2, 7):
            # Rotate the generated step across independent request groups. The regime census
            # below separately covers every captured decode step.
            step = 1 + (g - 2) % 4
            states = [common.load_real(kind, 2, g, layer, step, alt) for alt in (False, True)]
            x = states[0].clone()
            truths = [reference(st, w) for st in states]
            rchecks = [route_checks(st, w, cfg) for st in states]
            calls = {k: full(x, w, cfg, *spec, owner) for k, spec in SPECS.items()}
            calls.update(
                {"tuned_" + k: full(x, w, tuned[k], *spec, owner) for k, spec in SPECS.items()}
            )
            calls["prior_router"] = Arm(
                x, *w, "C_parallel", common.freeze("frozen")["2"]["C_parallel"]
            ).full
            calls.update(common.production_controls(x, w, a.snapshot))
            for name in ("rule_direct", "rule_group"):
                calls[name] = full(x, w, cfg, "native", name, owner)
            for st, tr in zip(states, truths):
                ids = tr[2]
                ov = counts(ids.tolist())
                for mask in (0, 511, owner.rule_mask):
                    arr = schedule(ids, cfg, mask)
                    if (mask >> ov) & 1:
                        check_grouped(
                            ids.cpu().numpy(), *(v.cpu().numpy() for v in arr), cfg["BLOCK_SIZE_M"]
                        )
                    else:
                        assert arr[2].item() == -16 * cfg["BLOCK_SIZE_M"]
                        assert torch.equal(arr[1], ids.flatten())
            cs, tm = timed_checked(
                calls,
                states,
                x.copy_,
                [(v[3], v[4]) for v in truths],
                1820 + g * 73 + layer,
                a.rounds,
            )
            if kind == "old_decode" and g == 2:
                from profile_guarded import capture

                data["trace"] = capture({k: graph(calls[k])[0].replay for k in SPECS})
            prob, ids = truths[0][1:3]
            affected = {
                policy: (lambda policy=policy: expert(x, w, prob, ids, cfg, policy, owner))
                for policy in ("stock", "direct", "group", "owner", "rule")
            }
            stage = common.measure(affected, 812 + g + layer, rounds=a.rounds)
            data["rows"].append(
                dict(
                    kind=kind,
                    layer=layer,
                    step=0 if "prefill" in kind else (1 if kind.startswith("old_") else step),
                    group=g,
                    routes=truths[0][2].tolist(),
                    overlap=counts(truths[0][2].tolist()),
                    route_checks=rchecks,
                    checks=cs,
                    timing=tm,
                    stage=stage,
                )
            )
            print("T2", kind, layer, g, flush=True)
    for g in range(2, 7):
        for step in range(1, 5):
            x = common.load_real("decode", 2, g, layer, step)
            _, ids = native.select(x, native.project(x, w[2]))
            data["census"].append(
                dict(layer=layer, group=g, step=step, overlap=counts(ids.tolist()))
            )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--screen", type=int, default=7)
    p.add_argument("--rounds", type=int, default=50)
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    owner = SimpleNamespace(owner=build_owner(), adaptive=build_owner(adaptive=True), rule_mask=0)
    cfg = json.loads((HERE.parents[1] / "router_generated_schedule/frozen.json").read_text())[
        "choices"
    ]["2"]["native"]
    with runfile(args.out, "two-token dispatch retest") as data:
        for tag in ("owner", "adaptive"):
            (args.out.parent / f"{tag}.patch").write_text(
                getattr(owner, tag).phase_patch, encoding="utf-8"
            )
        data.update(
            cfg=cfg,
            native=native.provenance(),
            census=[],
            sources={
                f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for f in HERE.glob("*.py")
            },
        )
        w = common.load_weights(args.snapshot)
        data["dev_overlap_rule"] = diagnostic(args, w, cfg, owner, data)
        owner.rule_mask = sum(
            1 << int(o) for o, p in data["dev_overlap_rule"].items() if p == "group"
        )
        tuned = train(args, w, owner, data)
        data["tuned"] = tuned
        # Candidate selected only on development inputs. The constant grouping decision
        # has no runtime readback. The mixed-policy oracle is recorded separately.
        dev = {p: [] for p in ("direct", "group")}
        for g in (0, 1):
            for step in range(1, 5):
                x = common.load_real("decode", 2, g, 0, step)
                calls = {k: graph(full(x, w, cfg, "native", k, owner))[0].replay for k in dev}
                tm = paired(calls, 927 + 17 * g + step, n=11, warm=3)
                for k in dev:
                    dev[k].append(median(tm["samples_us"][k]["event"]))
                data["rows"].append(dict(kind="policy_train", group=g, step=step, timing=tm))
        data["frozen_constant"] = min(dev, key=lambda k: sum(dev[k]))
        freeze = args.out.with_name("frozen.json")
        with freeze.open("x") as f:
            json.dump(
                dict(
                    configs=tuned,
                    selected=data["selected"],
                    constant=data["frozen_constant"],
                    overlap_sweep_rule=data["dev_overlap_rule"],
                ),
                f,
                indent=2,
            )
        for layer in (0, 8, 15):
            if layer:
                del w
                w = common.load_weights(args.snapshot, layer)
            run_real(args, layer, w, cfg, owner, tuned, data)


if __name__ == "__main__":
    main()
