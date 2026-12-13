"""Factor singleton diversion into classification, GEMV and combination on trained OLMoE."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from statistics import mean, median

import torch

from retest_vllm import common
from retest_vllm.route_controls import records
from router_generated_schedule import native
from router_generated_schedule.arms import Arm
from router_generated_schedule.data import fp32_oracle
from router_generated_schedule.measure import errors, graph, paired, reference, runfile
from router_generated_schedule.packed import build_packed_invoke
from router_generated_schedule.schedule_oracle import check_grouped, check_words
from router_generated_schedule.train import catalog

from .kernels import classify
from .tail import Stage, full, intercept

HERE = Path(__file__).resolve().parent
timed_checked = importlib.import_module("retest_vllm.01_direct_grouped.run").timed_checked
MODES = ("stock", "control", "separate", "fused")


def histogram(ids):
    c = ids.flatten().bincount(minlength=64)
    return {str(int(k)): int((c == k).sum()) for k in c.unique()}


def verify_flags(ids, a):
    counts = ids.flatten().bincount(minlength=64)
    for mode in ("control", "fused"):
        owners, flags = classify(ids, a[1], mode)
        expected = (
            (counts[ids.long()] == 1)
            if mode == "fused"
            else torch.zeros_like(ids, dtype=torch.bool)
        )
        assert torch.equal(flags.bool(), expected)
        n = a[2].item() // (a[0].numel() // a[1].numel())
        if n:
            live = a[1][:n].long()
            assert torch.equal(
                owners[:n].long(), torch.where((counts[live] == 1) & (mode == "fused"), -1, live)
            )


def diag(a, w, cfg, d):
    x = common.load_real("old_decode", 8, 0)
    rand = torch.Generator(device="cuda").manual_seed(2475)
    p = torch.randn(8, 64, device="cuda", generator=rand).softmax(-1).topk(8).values.contiguous()
    ids = torch.arange(64, device="cuda", dtype=torch.int32).view(8, 8)
    st = Stage(x, w, p, ids, cfg)
    graphs, fs = {}, {}
    for mode in MODES:

        def fn_stage(mode=mode):
            return st.run(mode, 16)

        def fn_block(mode=mode):
            with intercept(ids, w[1], p, mode, 16):
                return native.experts(x, *w[:2], p, ids, cfg, variant="passthrough")

        for scope, fn in (("stage", fn_stage), ("block", fn_block)):
            name = scope + "/" + mode
            graphs[name] = graph(fn)
            fs[name + "/eager"], fs[name + "/graph"] = fn, graphs[name][0].replay
    for seed in range(20):
        for rec in records(seed):
            if rec["family"] not in ("singletons", "matched_overlap") and rec["case"] not in (
                "disjoint",
                "all_shared",
                "four_buckets",
            ):
                continue
            ids.copy_(torch.tensor(rec["ids"], dtype=torch.int32, device="cuda"))
            st.refresh()
            check_grouped(
                ids.cpu().numpy(), *(v.cpu().numpy() for v in st.assignment), cfg["BLOCK_SIZE_M"]
            )
            verify_flags(ids, st.assignment)
            gold = st.reference()
            full_fp32 = fp32_oracle(x, *w[:2], p, ids)
            baseline = st.run("stock", 16)
            checks = {}
            for name, (g, out) in graphs.items():
                eager = fs[name + "/eager"]()
                out.fill_(float("nan"))
                g.replay()
                err, b = (
                    errors(out, gold if name.startswith("stage/") else full_fp32),
                    errors(out, baseline),
                )
                checks[name] = dict(
                    passed=err["passed"] and b["passed"] and torch.equal(out, eager),
                    fp32=err,
                    native=b,
                    native_bitwise=torch.equal(out, baseline),
                )
            parity = {
                scope: torch.equal(graphs[scope + "/separate"][1], graphs[scope + "/fused"][1])
                for scope in ("block", "stage")
            }
            confirm = rec["family"] == "anchors" or (
                rec["level"] in ((0, 8, 16) if rec["family"] == "singletons" else (0, 3, 6))
            )
            rounds = a.rounds if confirm and 5 <= seed <= 9 else a.screen
            tm = paired(fs, 7721 + 67 * seed + rec["level"], n=rounds, warm=2)
            d["rows"].append(
                dict(
                    kind="synthetic",
                    **rec,
                    histogram=histogram(ids),
                    checks=checks,
                    fused_separate_bitwise=parity,
                    timing=tm,
                )
            )
        print("singleton diagnostic seed", seed, flush=True)


def specs():
    return {r + "_" + m: (r, m) for r in ("N", "F") for m in MODES}


def train(w, d):
    tiles = [(cfg, 16 if j % 2 == 0 else 32) for j, cfg in enumerate(catalog(8))]
    scores = {name: [[] for _ in tiles] for name in specs()}
    for name, (router, mode) in specs().items():
        for g, kind in ((0, "prefill"), (1, "decode")):
            x = common.load_real(kind, 8, g)
            calls = {
                str(j): graph(full(x, w, cfg, router, mode, bn))[0].replay
                for j, (cfg, bn) in enumerate(tiles)
            }
            tm = paired(calls, 1834 + 91 * g, n=11, warm=3)
            times = [median(tm["samples_us"][str(i)]["event"]) for i in range(len(tiles))]
            for i, t in enumerate(times):
                scores[name][i].append(t / min(times))
            d["rows"].append(dict(kind="train", group=g, method=name, timing=tm))
    tuned = {
        name: tiles[min(range(len(tiles)), key=lambda j: mean(s[j]))] for name, s in scores.items()
    }
    ranks = {k: [] for k in specs() if k.endswith(("fused", "separate"))}
    invalid = set()
    for g, kind in ((0, "prefill"), (1, "decode")):
        x = common.load_real(kind, 8, g)
        truth = reference(x, w)
        fns, checks = {}, {}
        for k, (r, m) in specs().items():
            gg, y = graph(full(x, w, tuned[k][0], r, m, tuned[k][1]))
            gg.replay()
            correct = errors(y, truth[3])["passed"] and errors(y, truth[4])["passed"]
            if r == "F":
                lgt, prob, ids, _ = Arm(x, *w, "D", tuned[k][0]).producer(
                    prepare=True, diagnostic=True
                )
                correct = (
                    correct
                    and torch.equal(ids, truth[2])
                    and torch.allclose(prob, truth[1], rtol=2e-5, atol=2e-6)
                    and torch.allclose(lgt.float(), truth[0].float(), rtol=0.03, atol=0.02)
                )
            checks[k] = correct
            if not correct:
                invalid.add(k)
            fns[k] = gg.replay
        tm = paired(fns, 74 + 114 * g, n=50, warm=3)
        for k in ranks:
            samples = tm["samples_us"]
            ranks[k].append(
                median(t / s for t, s in zip(samples[k]["event"], samples["N_stock"]["event"]))
            )
        d["rows"].append(dict(kind="selection", group=g, checks=checks, timing=tm))
    return tuned, min((k for k in ranks if k not in invalid), key=lambda k: mean(ranks[k]))


def real(a, w, layer, cfg, tuned, reader, d):
    kinds = (["old_decode", "old_mixed_decode", "old_prefill"] if layer == 0 else []) + [
        "decode",
        "prefill",
    ]
    for kind in kinds:
        for g in range(2, 7):
            step = 1 + (g - 2) % 4
            states = [common.load_real(kind, 8, g, layer, step, alt) for alt in (False, True)]
            gold = [reference(st, w) for st in states]
            x = states[0].clone()
            routes = []
            prior_checks = []
            for st, truth in zip(states, gold):
                logits, q, j, desc = Arm(st, *w, "D", cfg).producer(prepare=True, diagnostic=True)
                check_grouped(
                    j.cpu().numpy(), *(v.cpu().numpy() for v in desc), cfg["BLOCK_SIZE_M"]
                )
                verify_flags(j, desc)
                pc = torch.allclose(q, truth[1], rtol=2e-5, atol=2e-6)
                exact = torch.equal(j, truth[2])
                lc = torch.allclose(logits.float(), truth[0].float(), rtol=0.03, atol=0.02)
                routes.append(
                    dict(
                        passed=pc and exact and lc,
                        exact=exact,
                        prob_close=pc,
                        logits_close=lc,
                        max_prob_error=float((q - truth[1]).abs().max()),
                    )
                )
                old = Arm(
                    st, *w, "P1_parallel", common.freeze("frozen")["8"]["P1_parallel"], reader
                )
                logits, prob, ids, packed = old.producer(prepare=True, diagnostic=True)
                check_words(ids.cpu().numpy(), packed[0].cpu().numpy())
                same = torch.equal(ids, truth[2])
                close = torch.allclose(prob, truth[1], rtol=2e-5, atol=2e-6)
                lc = torch.allclose(logits.float(), truth[0].float(), rtol=0.03, atol=0.02)
                prior_checks.append(
                    dict(
                        passed=same and close and lc,
                        exact=same,
                        prob_close=close,
                        logits_close=lc,
                        max_prob_error=float((prob - truth[1]).abs().max()),
                    )
                )
            fns = {k: full(x, w, cfg, r, m, 16) for k, (r, m) in specs().items()}
            fns.update(
                {
                    "tuned_" + k: full(x, w, tuned[k][0], r, m, tuned[k][1])
                    for k, (r, m) in specs().items()
                }
            )
            fns.update(common.production_controls(x, w, a.snapshot))
            fns["prior_router"] = Arm(
                x, *w, "P1_parallel", common.freeze("frozen")["8"]["P1_parallel"], reader
            ).full
            cs, tm = timed_checked(
                fns, states, x.copy_, [(v[3], v[4]) for v in gold], 774 + 19 * g + layer, a.rounds
            )
            if kind == "old_mixed_decode" and g == 2:
                from profile_guarded import capture

                d["trace"] = capture({k: graph(fns[k])[0].replay for k in specs()})
            # Stage-only timing restores the same rounded activations and original slots.
            # Neither a router nor prep belongs inside the affected FC2+combine interval.
            st = Stage(x, w, gold[0][1], gold[0][2], cfg)
            stage = common.measure(
                {m: (lambda m=m: st.run(m, 16)) for m in MODES}, 719 + g + layer, rounds=a.rounds
            )
            d["rows"].append(
                dict(
                    kind=kind,
                    group=g,
                    step=0 if "prefill" in kind else (1 if kind.startswith("old_") else step),
                    layer=layer,
                    routes=gold[0][2].tolist(),
                    histogram=histogram(gold[0][2]),
                    checks=cs,
                    route_checks=routes,
                    packed_route_checks=prior_checks,
                    timing=tm,
                    stage=stage,
                )
            )
            print("singleton", kind, layer, g, flush=True)
    for g in range(2, 7):
        for step in range(1, 5):
            x = common.load_real("decode", 8, g, layer, step)
            _, i = common.native_ids(x, w)
            d["census"].append(dict(layer=layer, group=g, step=step, histogram=histogram(i)))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--screen", type=int, default=5)
    p.add_argument("--rounds", type=int, default=50)
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    cfg = common.freeze("frozen")["8"]["native"]
    reader = build_packed_invoke()
    with runfile(args.out, "selective down retest") as d:
        d.update(
            cfg=cfg,
            native=native.provenance(),
            census=[],
            sources={
                f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for f in HERE.glob("*.py")
            },
        )
        w = common.load_weights(args.snapshot)
        diag(args, w, cfg, d)
        tuned, selected = train(w, d)
        d.update(tuned=tuned, selected=selected)
        with args.out.with_name("frozen.json").open("x") as f:
            json.dump(dict(configs=tuned, selected=selected), f, indent=2)
        for layer in (0, 8, 15):
            if layer:
                del w
                w = common.load_weights(args.snapshot, layer)
            real(args, w, layer, cfg, tuned, reader, d)


if __name__ == "__main__":
    main()
