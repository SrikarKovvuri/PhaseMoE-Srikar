"""Paired stage, expert-block and genuine routed-block tests shared with experiment 04."""

import argparse
import gc
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import mean, median

import torch
import triton.language as tl

from retest_vllm import common
from retest_vllm.route_controls import records
from router_generated_schedule import native
from router_generated_schedule.arms import Arm
from router_generated_schedule.data import fingerprint, fp32_oracle
from router_generated_schedule.measure import graph, paired, reference, validate
from router_generated_schedule.measure import runfile as base_runfile
from router_generated_schedule.model_compare import observe
from router_generated_schedule.packed import build_packed_invoke
from router_generated_schedule.schedule_oracle import check_grouped

from . import prefill64
from .kernel import Variant, native_binary_probe

HERE = Path(__file__).resolve().parent
CONFIGS = [
    dict(
        BLOCK_SIZE_M=m,
        BLOCK_SIZE_N=n,
        BLOCK_SIZE_K=k,
        GROUP_SIZE_M=1,
        SPLIT_K=1,
        num_warps=4,
        num_stages=2,
    )
    for m, n, k in ((16, 64, 32), (16, 64, 64), (16, 128, 64), (32, 64, 32))
]


@contextmanager
def runfile(path, kind):
    with base_runfile(path, kind) as d:
        dirs = [HERE]
        if "persistent" in kind:
            dirs.append(HERE.parent / "04_persistent")
        files = [
            HERE.parent / p
            for p in ("common.py", "capture.py", "route_controls.py", "routes.jsonl")
        ]
        files.extend(p for folder in dirs for p in folder.glob("*.py"))
        d["retest_source_sha256"] = {
            p.relative_to(HERE.parent).as_posix(): hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for p in files
        }
        d["frozen_controls_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in common.ORIGINAL.glob("*choices.json")
        }
        d["weight_revision"] = "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
        staged = HERE.parent / "inputs" / "weights.json"
        if staged.exists():
            d["weight_manifest_sha256"] = hashlib.sha256(staged.read_bytes()).hexdigest()
        manifest = HERE.parent / "inputs" / "manifest.json"
        if manifest.exists():
            d["new_capture_sha256"] = json.loads(manifest.read_text())["input_sha256"]
        freeze = path.parent / "frozen.json"
        if freeze.exists():
            d["training_choices_sha256"] = hashlib.sha256(freeze.read_bytes()).hexdigest()
        yield d


def synthetic(rec, w, cfg):
    ids = torch.tensor(rec["ids"], dtype=torch.int32, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(rec["seed"] + 93451)
    t = len(ids)
    # A fixed draw count preserves the prefix when the occupancy pair grows T64 to T68.
    x = torch.randn((68, 2048), generator=g, device="cuda", dtype=torch.bfloat16)[:t]
    probs = torch.randn((68, 64), generator=g, device="cuda")[:t].softmax(-1).topk(8).values
    assignment = native.prepare_assignment(ids, cfg, grouped=True)
    bm = cfg["BLOCK_SIZE_M"]
    check_grouped(ids.cpu().numpy(), *(a.cpu().numpy() for a in assignment), bm)
    loads = torch.bincount(ids.flatten().long(), minlength=64).tolist()
    info = {k: v for k, v in rec.items() if k != "ids"}
    info.update(
        loads=loads,
        tiles=sum((n + bm - 1) // bm for n in loads),
        one_live_tiles=sum(n % bm == 1 for n in loads),
        routes_sha256=fingerprint(ids),
        input_sha256=fingerprint(x),
        prob_sha256=fingerprint(probs),
    )
    return x, ids, probs, assignment, info


class TileStages:
    def __init__(self, x, w, p, assignment, cfg):
        self.op = native._runtime()[0]
        self.x, self.w, self.cfg = x, w, cfg
        self.gate, self.act, self.down = (
            x.new_empty((len(x), 8, 2048)),
            x.new_empty((len(x) * 8, 1024)),
            x.new_empty((len(x), 8, 2048)),
        )
        self.shared = dict(
            A_scale=None,
            B_scale=None,
            topk_weights=p,
            sorted_token_ids=assignment[0],
            expert_ids=assignment[1],
            num_tokens_post_padded=assignment[2],
            config=cfg,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )
        self.fc1(self.op.invoke_fused_moe_triton_kernel)
        self.op.apply_moe_activation(self.op.MoEActivation.SILU, self.act, self.gate.flatten(0, 1))
        self.fc2(self.op.invoke_fused_moe_triton_kernel)
        self.base = [self.gate.clone(), self.down.clone()]

    def fc1(self, invoke):
        return invoke(self.x, self.w[0], self.gate, top_k=8, mul_routed_weight=False, **self.shared)

    def fc2(self, invoke):
        return invoke(
            self.act, self.w[1], self.down, top_k=1, mul_routed_weight=True, **self.shared
        )


def stages_and_block(rec, w, cfg, variants):
    from router_generated_schedule.measure import errors

    x, ids, p, assignment, info = synthetic(rec, w, cfg)
    stage = TileStages(x, w, p, assignment, cfg)
    native_invoke = native._runtime()[0].invoke_fused_moe_triton_kernel
    stock = native.experts(x, *w[:2], p, ids, cfg)
    truth = fp32_oracle(x, *w[:2], p, ids)
    functions, checks = {}, {}
    for k, v in {"stock": native_invoke, **variants}.items():
        for ix, (name, fn, buf) in enumerate(
            (("fc1", stage.fc1, stage.gate), ("fc2", stage.fc2, stage.down))
        ):
            if name == "fc1" and isinstance(v, Variant) and 1 not in v.stages:
                continue
            call = partial(fn, v)
            buf.fill_(float("nan"))
            call()
            checks[k + "/" + name] = errors(buf, stage.base[ix])
            checks[k + "/" + name]["bitwise"] = torch.equal(buf, stage.base[ix])
            functions[k + "/" + name] = call
        fn = partial(native.experts, x, *w[:2], p, ids, cfg, variant="passthrough", invoke=v)
        out = fn()
        checks[k + "/block"] = {
            "native": errors(out, stock),
            "fp32": errors(out, truth),
            "bitwise": torch.equal(out, stock),
        }
        checks[k + "/block"]["passed"] = all(
            checks[k + "/block"][s]["passed"] for s in ("native", "fp32")
        )
        functions[k + "/block"] = fn
    return functions, info, checks


def make_variant(op, schedule, name, bound, workers=24):
    if schedule == "tail":
        mode = {"fixed": 0, "dispatch": 1, "short": 2, "fc1_only": 2, "fc2_only": 2}[name]
        stages = {"fc1_only": (1,), "fc2_only": (2,)}.get(name, (1, 2))
        return Variant(op, schedule, mode=mode, bound=bound, stages=stages)
    num = 0 if name in ("static", "static_col") else workers
    order = int(name in ("column", "static_col"))
    return Variant(op, schedule, workers=num, order=order, bound=bound, stages=(2,))


def poison_probe(rec, w, cfg, variants):
    """Replay after replacing input, owners, slots, probabilities and poisoning outputs."""
    from router_generated_schedule.measure import errors

    x, ids, prob, assn, info = synthetic(rec, w, cfg)
    nxt = next(
        r
        for r in records(rec["seed"] + 1)
        if (r["family"], r["case"], r["level"]) == (rec["family"], rec["case"], rec["level"])
    )
    y, ids2, p2, assn2, _ = synthetic(nxt, w, cfg)
    stage = TileStages(x, w, prob, assn, cfg)
    expected = TileStages(y, w, p2, assn2, cfg)
    truth = fp32_oracle(y, *w[:2], p2, ids2)
    out = {}
    orig_prob = prob.clone()
    for name, v in variants.items():
        x.copy_(y.neg())
        prob.copy_(orig_prob)

        def fn():
            stage.fc1(v)
            stage.op.apply_moe_activation(
                stage.op.MoEActivation.SILU, stage.act, stage.gate.flatten(0, 1)
            )
            stage.fc2(v)
            target = torch.empty_like(x)
            stage.op.ops.moe_sum(stage.down, target)
            return target

        g, result = graph(fn)
        for a, b in zip(assn, assn2):
            a.fill_(-1)
            a.copy_(b)
        x.copy_(y)
        prob.copy_(p2)
        for dest in (stage.gate, stage.act, stage.down, result):
            dest.fill_(float("nan"))
        g.replay()
        out[name] = {
            label: errors(buf, gold)
            for label, buf, gold in (
                ("fc1", stage.gate, expected.base[0]),
                ("fc2", stage.down, expected.base[1]),
                ("combined_fp32", result, truth),
            )
        }
        for buf, orig in zip(assn, native.prepare_assignment(ids, cfg, grouped=True)):
            buf.copy_(orig)
    return dict(
        initial_routes_sha256=info["routes_sha256"],
        changed_routes_sha256=fingerprint(ids2),
        results=out,
    )


def artifact(binary):
    import ctypes
    import re

    ptx = binary.asm["ptx"]
    sass = None
    sass_error = "No SASS text returned"
    try:
        sass = binary.asm["sass"]
    except Exception as exc:
        sass_error = str(exc)
    props = torch.cuda.get_device_properties(0)
    attr = {
        k: getattr(props, k, None)
        for k in (
            "regs_per_multiprocessor",
            "shared_memory_per_multiprocessor",
            "max_threads_per_multi_processor",
            "multi_processor_count",
        )
    }
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        blocks = ctypes.c_int()
        result = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blocks),
            ctypes.c_void_p(binary.function),
            ctypes.c_int(32 * binary.metadata.num_warps),
            ctypes.c_size_t(binary.metadata.shared),
        )
        if result != 0:
            raise RuntimeError(f"CUDA occupancy error {result}")
        theoretical = dict(
            max_blocks_per_sm=blocks.value,
            max_warps_per_sm=blocks.value * binary.metadata.num_warps,
        )
    except (OSError, RuntimeError, TypeError, AttributeError) as exc:
        theoretical = {"unavailable": str(exc)}
    return {
        "driver_occupancy": theoretical,
        "n_regs": binary.n_regs,
        "n_spills": binary.n_spills,
        "shared_bytes": binary.metadata.shared,
        "warps": binary.metadata.num_warps,
        "cubin_sha256": hashlib.sha256(binary.asm["cubin"]).hexdigest(),
        "ptx": ptx,
        "sass": sass,
        "ptx_sha256": hashlib.sha256(ptx.encode()).hexdigest(),
        "ptx_static_opcodes": dict(
            Counter(
                re.findall(r"^\s*(?:@!?%p\d+\s+)?([a-z][a-z0-9_.]*)\s+[^;]+;", ptx, re.MULTILINE)
            )
        ),
        "sass_sha256": hashlib.sha256(sass.encode()).hexdigest() if sass else None,
        "sass_static_opcodes": dict(
            Counter(re.findall(r"\t\s*(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]+)", sass))
        )
        if sass
        else {},
        "sass_error": None if sass else sass_error,
        "device_limits": attr,
    }


def real_arms(x, w, cfg, schedule, worker, selector=None):
    op = native._runtime()[0]
    best = "short" if schedule == "tail" else (selector or "row")
    v = make_variant(op, schedule, best, None, worker)
    arms = {}
    for label, router, invoke in (
        ("N0", "A", None),
        ("NX", "A", v),
        ("F0", "D", None),
        ("FX", "D", v),
    ):
        a = Arm(x, *w, router, cfg)
        a.reader = invoke
        arms[label] = a
    return arms


def train(args, path, schedule, w):
    """Freeze worker count independently before comparing order; same tiles for all 4 candidates."""
    op = native._runtime()[0]
    scores = defaultdict(lambda: defaultdict(list))
    worker, order = 24, "row"
    with runfile(path, "independent development " + schedule) as out:
        if schedule == "persistent":
            from importlib import import_module

            worker, order = import_module("retest_vllm.04_persistent.order").tune_workers(
                w, CONFIGS[0], op, out, make_variant, synthetic, TileStages
            )
        for group in (0, 1):
            kind = "decode" if group else "prefill"
            x = common.load_real(kind, 8, group, layer=0)
            truth = reference(x, w)
            for method in ("N0", "NX", "F0", "FX"):
                jobs = {}
                passed = {}
                for i, cfg in enumerate(CONFIGS):
                    a = real_arms(x, w, cfg, schedule, worker, order)[method]
                    g, o = graph(a.full)
                    passed[str(i)] = validate(a, truth, g, o)["passed"]
                    jobs[str(i)] = g.replay
                times = paired(jobs, 991 + group, n=11, warm=3)
                fastest = min(median(z["event"]) for z in times["samples_us"].values())
                for k, z in times["samples_us"].items():
                    scores[method][k].append(median(z["event"]) / fastest if passed[k] else 1e9)
                out["rows"].append(
                    dict(
                        phase="real_tiles", group=group, method=method, passes=passed, timing=times
                    )
                )
        t64 = prefill64.tune(args.snapshot, w, out, CONFIGS, make_variant, schedule, worker, order)
    choice = {k: min(vals, key=lambda i: mean(vals[i])) for k, vals in scores.items()}
    frozen = dict(
        worker=worker,
        order=order,
        tiles=CONFIGS,
        real_tiles=choice,
        prefill64=t64,
        archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    with (args.out / "frozen.json").open("x") as f:
        json.dump(frozen, f, indent=2)
    return frozen


def cliff_endpoints(seed, w, rounds):
    base = next(r for r in records(seed) if r["family"] == "cliff" and r["level"] == 0)
    experts = sorted({e for row in base["ids"] for e in row})
    extra = [experts[i : i + 8] for i in range(0, 32, 8)]
    fns = {}
    meta = []
    checks = {}
    for n, matrix in ((16, base["ids"]), (17, base["ids"] + extra)):
        rec = dict(seed=seed, family="occupancy_pair", case="uniform", level=n, edit="", ids=matrix)
        variants = {
            k: make_variant(native._runtime()[0], "tail", k, None)
            for k in ("fixed", "dispatch", "short")
        }
        jobs, info, ck = stages_and_block(rec, w, CONFIGS[0], variants)
        fns.update({str(n) + "/" + key: fn for key, fn in jobs.items()})
        meta.append(info)
        checks[str(n)] = ck
    return dict(
        seed=seed,
        info=meta,
        checks=checks,
        timing=common.measure(fns, 3183 + seed, rounds=rounds, warm=3),
    )


def diagnostic(args, schedule, w, frozen):
    op = native._runtime()[0]
    path = args.out / "diagnostic.json.gz"
    resources = {}
    with runfile(path, schedule + " route-controlled expert blocks") as out:
        out["pinned_runtime"] = native.provenance()
        for seed in range(5, 20):
            for rec in records(seed):
                if schedule == "tail":
                    if rec["family"] not in ("cliff", "cliff_control"):
                        continue
                elif not (
                    rec["family"] == "cliff"
                    and rec["level"] in (0, 8, 16)
                    or rec["family"] == "anchors"
                    and rec["case"] in ("disjoint", "four_buckets", "all_shared")
                ):
                    continue
                # Five 50-round trials on full-range anchor endpoints, all other
                # permutations are screened. Reuse one set of captured stage buffers.
                confirm = seed < 10 and (
                    rec["family"] == "cliff"
                    and rec["level"] in (0, 16)
                    or rec["family"] == "cliff_control"
                    and rec["level"] == 8
                    or rec["family"] == "anchors"
                )
                # Full dose curve for seed 5 and balanced coverage of every label
                # permutation. Other seeds retain both endpoints and both controls.
                if schedule == "tail" and seed > 5 and rec["level"] not in (0, 8, 16):
                    continue
                if rec["family"] == "cliff_control" and rec["edit"] == "away" and rec["level"] == 0:
                    continue
                load = Counter(e for row in rec["ids"] for e in row)
                realtiles = sum((n + 15) // 16 for n in load.values())
                bound = realtiles if schedule == "persistent" else None
                names = (
                    ["fixed", "dispatch", "short"]
                    if schedule == "tail"
                    else ["static", "row", "column", "static_col"]
                )
                vs = {n: make_variant(op, schedule, n, bound, frozen["worker"]) for n in names}
                fns, info, checks = stages_and_block(rec, w, CONFIGS[0], vs)
                if schedule == "persistent":
                    fns.pop("stock/fc1")
                n = args.rounds if confirm else args.screen
                times = common.measure(fns, 593 + seed + rec["level"], rounds=n, warm=2)
                out["rows"].append(
                    dict(**info, rounds=n, confirm=confirm, checks=checks, timing=times)
                )
                if seed == 5 and rec["family"] == "cliff" and rec["level"] == 16:
                    from profile_guarded import capture

                    out["changed_graph"] = poison_probe(rec, w, CONFIGS[0], vs)
                    out["trace"] = capture({k: graph(fn)[0].replay for k, fn in fns.items()})
                    xx, _, prob, assn, _ = synthetic(rec, w, CONFIGS[0])
                    bench = TileStages(xx, w, prob, assn, CONFIGS[0])
                    baseline_probe = native_binary_probe(op)
                    for ix, func in enumerate((bench.fc1, bench.fc2), 1):
                        resources["stock/fc" + str(ix)] = artifact(func(baseline_probe))
                    for tag, v in vs.items():
                        for st in v.stages:
                            fn = bench.fc1 if st == 1 else bench.fc2
                            resources[f"{tag}/fc{st}"] = artifact(fn(v))
                    (args.out / "vllm.patch").write_text(v.patch, encoding="utf-8")
                if rec["family"] == "cliff" and rec["level"] == 16:
                    print(schedule, "diagnostic", seed, flush=True)
        out["resources"] = resources
        if schedule == "tail":
            out["endpoint_pairs"] = [cliff_endpoints(seed, w, args.rounds) for seed in range(5, 10)]


def routed(args, schedule, frozen, layer0):
    p = args.out / "routed.json.gz"
    packed = build_packed_invoke()
    with runfile(p, schedule + " trained layer routing") as out:
        for layer in (0, 8, 15):
            w = layer0 if layer == 0 else common.load_weights(args.snapshot, layer)
            for kind in (
                ("old_decode", "old_mixed_decode", "old_prefill", "decode", "prefill")
                if layer == 0
                else ("decode", "prefill")
            ):
                for group in range(2, 7):
                    step = 1 + (group - 2) % 4
                    states = [
                        common.load_real(kind, 8, group, layer, step, alternate=v)
                        for v in (False, True)
                    ]
                    x = states[0].clone()
                    production = common.production_controls(x, w, args.snapshot)
                    refs = [reference(st, w) for st in states]
                    base = real_arms(x, w, CONFIGS[0], schedule, frozen["worker"], frozen["order"])
                    arms = {"matched/" + k: v for k, v in base.items()}
                    probes = (
                        ("fixed", "dispatch", "fc1_only", "fc2_only")
                        if schedule == "tail"
                        else ("static", "row", "column")
                    )
                    for probe in probes:
                        reader = make_variant(
                            native._runtime()[0], schedule, probe, None, frozen["worker"]
                        )
                        for label, route in (("N", "A"), ("F", "D")):
                            arm = Arm(x, *w, route, CONFIGS[0])
                            arm.reader = reader
                            arms["matched/" + label + probe] = arm
                    for arm, i in frozen["real_tiles"].items():
                        arms["tuned/" + arm] = real_arms(
                            x, w, CONFIGS[int(i)], schedule, frozen["worker"], frozen["order"]
                        )[arm]
                    arms["packed"] = Arm(
                        x, *w, "P1_parallel", common.freeze("frozen")["8"]["P1_parallel"], packed
                    )
                    jobs, checks = {}, {}
                    for k, a in arms.items():
                        x.copy_(states[0])
                        g, output = graph(a.full)
                        checks[k] = []
                        for st, truth in zip(states, refs):
                            x.copy_(st)
                            checks[k].append(validate(a, truth, g, output))
                        jobs[k + "/graph"] = g.replay
                        jobs[k + "/eager"] = a.full
                    for k, fn in production.items():
                        g, ck = observe(fn, states, refs, x)
                        checks[k] = ck
                        jobs[k + "/graph"] = g.replay
                        jobs[k + "/eager"] = fn
                    x.copy_(states[0])
                    times = paired(jobs, 719 + group + 29 * layer, n=args.rounds, warm=3)
                    if group == 2 and layer == 0 and kind == "old_mixed_decode":
                        from profile_guarded import capture

                        out["trace"] = capture(
                            {
                                k: v
                                for k, v in jobs.items()
                                if k.endswith("/graph") and not k.startswith("tuned/")
                            }
                        )
                    out["rows"].append(
                        dict(
                            kind=kind,
                            layer=layer,
                            step=step,
                            group=group,
                            x_sha256=fingerprint(states[0]),
                            changed_x_sha256=fingerprint(states[1]),
                            checks=checks,
                            timing=times,
                        )
                    )
                    print(schedule, "real", kind, layer, group, flush=True)
                gc.collect()
            common._context.close()
            factory64 = prefill64.ModelBlock(*w, snapshot=args.snapshot)
            with factory64.context(64):
                for group in range(2, 7):
                    out.setdefault("prefill64", []).append(
                        prefill64.confirm(
                            args.snapshot,
                            group,
                            layer,
                            w,
                            factory64,
                            frozen,
                            CONFIGS,
                            make_variant,
                            schedule,
                            args.rounds,
                        )
                    )
            del factory64


@torch.inference_mode()
def main(schedule):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--screen", type=int, default=4)
    p.add_argument(
        "--phase", choices=["all", "train", "diagnostic", "routed", "smoke"], default="all"
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    w = common.load_weights(args.snapshot)
    if args.phase == "smoke":
        rec = next(r for r in records(0) if r["family"] == "cliff" and r["level"] == 16)
        names = (
            ["fixed", "dispatch", "short"] if schedule == "tail" else ["static", "row", "column"]
        )
        vs = {n: make_variant(native._runtime()[0], schedule, n, None, 24) for n in names}
        f, info, checks = stages_and_block(rec, w, CONFIGS[0], vs)
        print(info["tiles"], {k: v["passed"] for k, v in checks.items()}, flush=True)
        common.measure(f, 301, rounds=2, warm=1)
        return
    if args.phase in ("train", "all"):
        frozen = train(args, args.out / "train.json.gz", schedule, w)
    else:
        frozen = json.loads((args.out / "frozen.json").read_text())
    if args.phase in ("diagnostic", "all"):
        diagnostic(args, schedule, w, frozen)
    if args.phase in ("routed", "all"):
        routed(args, schedule, frozen, w)
