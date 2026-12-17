"""Matched BF16 expert-path study. See README for the exact comparison boundary."""

import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from ops import SOURCES, VLLM, align, ballot, builder, invoke, native, ops, owner
from prior_art import sglang_prior as sg

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "qwen35_validation/results/capture/cases.jsonl"
BF = torch.bfloat16
# Equal search budget. Exclude the oracle from selection and rankings.
TILES = [
    (16, 64, 128, 4, 3),
    (16, 128, 64, 8, 3),
    (16, 64, 64, 4, 3),
    (16, 128, 128, 4, 3),
    (16, 64, 128, 4, 4),
    (32, 64, 64, 4, 3),
]


def cfg(i):
    m, n, k, w, s = TILES[i]
    return dict(
        BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k, GROUP_SIZE_M=1, num_warps=w, num_stages=s
    )


@triton.jit
def _act(g, y, I: tl.constexpr):
    j = tl.program_id(0) * 256 + tl.arange(0, 256)
    base = (j // I) * (I * 2) + j % I
    x = tl.load(g + base).to(tl.float32)
    v = tl.load(g + base + I).to(tl.float32)
    tl.store(y + j, x * tl.sigmoid(x) * v)


def safe(ids, e):
    assert 1 <= len(ids) <= 64 and all(
        len(row) == len(set(row)) == 8 and min(row) >= 0 and max(row) < e for row in ids
    )


def descriptor_check(d, ids, bm):
    if d[0] is None:
        assert d[1].tolist() == sum(ids, []) and d[2].item() == len(ids) * 8 * bm
        return
    sorted_ids, owners, post = d
    slots = sum(ids, [])
    end = post.item()
    assert (
        end == sum((n + bm - 1) // bm * bm for n in Counter(slots).values())
        and end <= sorted_ids.numel()
    )
    actual = []
    for block, expert in zip(
        sorted_ids[:end].view(-1, bm).tolist(), owners[: end // bm].tolist(), strict=True
    ):
        assert expert in slots
        for x in block:
            if x == len(slots):
                continue
            assert 0 <= x < len(slots) and slots[x] == expert
            actual.append(x)
    assert sorted(actual) == list(range(len(slots)))


def prepare(key, ids, c, e):
    bm = c["BLOCK_SIZE_M"]
    if key in ("direct", "implicit", "ballot"):
        return None, ids.view(-1), ids.new_full((1,), ids.numel() * bm)
    if key == "native":
        return align(ids, bm, e)
    if key == "builder":
        return builder(ids, bm, e)
    if key == "stock":
        return ops()._prepare_expert_assignment(ids, c, len(ids), 8, e, None)
    return sg.prepare(ids, c, e, "auto" if key == "sg" else key)


def captured(fn, warm=3):
    for _ in range(warm):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        out = fn()
    g.replay()
    return g, out


def error(v, ref):
    delta = (v.float() - ref).abs()
    rel = (delta.norm() / ref.norm().clamp(min=1e-8)).item()
    peak = delta.max().item()
    assert rel < 0.02 and peak < 0.03, (rel, peak)
    return [rel, peak]


def measure(graphs, rounds, rng, repeat=1, prime=0):
    names = list(graphs)
    for name in names:
        graphs[name].replay()
    if prime:
        end = time.perf_counter() + prime
        while time.perf_counter() < end:
            for name in names:
                graphs[name].replay()
            torch.cuda.current_stream().synchronize()
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    b.record()
    b.synchronize()
    timing = []
    for _ in range(rounds):
        rng.shuffle(names)
        row = {}
        for name in names:
            g = graphs[name]
            start = time.perf_counter_ns()
            a.record()
            g.replay()
            b.record()
            b.synchronize()
            elapsed = (time.perf_counter_ns() - start) * 0.001 / repeat
            row[name] = [a.elapsed_time(b) * 1000 / repeat, elapsed]
        timing.append(row)
    return timing


def telemetry():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()


def synth(e, t, shared, seed):
    # Equal common subset and disjoint remainder, including zero- and full-reuse controls.
    r = random.Random(seed)
    pool = r.sample(range(e), e)
    result = []
    for j in range(t):
        start = shared + j * (8 - shared)
        row = pool[:shared] + pool[start : start + 8 - shared]
        r.shuffle(row)
        result.append(row)
    safe(result, e)
    return result


def cases(e, t, trial, train=False):
    seed = 730000 + e * 10 + t * 10000 + trial * 431
    if train:
        if PROBE:
            seed += 5749183
        r = random.Random(seed)
        yield (
            "dev",
            synth(e, t, 1, seed) if t <= 16 else [r.sample(range(e), 8) for _ in range(t)],
            seed,
        )
        return
    if t <= 8:
        for k in [0, 2, 8] if t > 1 else [0]:
            yield f"share{k}", synth(e, t, k, seed + k * 101), seed
    if e == 256 and t <= 8:
        for step in (1, 64, 128):
            x = next(
                x
                for x in ROUTES
                if x["split"] == "heldout"
                and x["group"] == trial
                and x["layer"] == [0, 19, 39, 9, 29][trial]
                and x["step"] == step
            )
            yield "trace" + str(step), x["ids"][:t], seed
    if t > 8 or e != 256:
        r = random.Random(seed)
        yield "uniform", [r.sample(range(e), 8) for _ in range(t)], seed


def arms(t, e):
    a = ["direct", "native", "sg"]
    if t <= 8:
        a += ["builder"]
        if t in (2, 4, 8):
            a += ["implicit"]
        if t == 8 and PROBE:
            a += ["ballot"]
        # Opposite SGLang path is a forced diagnostic.
        a += ["single_cta" if sg.select(8 * t, 16, e) == "pairwise" else "pairwise"]
    return a


class Bank:
    def __init__(self, e, h, i):
        self.e, self.h, self.i = e, h, i
        gen = torch.Generator(device="cuda").manual_seed(65611 + e + h + i)
        self.w1 = torch.empty(e, 2 * i, h, dtype=BF, device="cuda").normal_(0, 0.015, generator=gen)
        self.w2 = torch.empty(e, h, i, dtype=BF, device="cuda").normal_(0, 0.015, generator=gen)

    def buffers(self, t):
        def empty(*shape):
            return torch.empty(shape, device="cuda", dtype=BF)

        self.t = t
        self.ids = torch.empty((t, 8), device="cuda", dtype=torch.int32)
        self.w = torch.empty((t, 8), device="cuda", dtype=torch.float32)
        self.x = empty(t, self.h)
        self.up = empty(t, 8, 2 * self.i)
        self.mid = empty(t * 8, self.i)
        self.down = empty(t, 8, self.h)
        self.y = empty(t, self.h)
        self.free = {}

    def load(self, ids, seed):
        safe(ids, self.e)
        assert len(ids) == self.t
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.ids.copy_(torch.tensor(ids, dtype=torch.int32, device="cuda"))
        self.x.normal_(generator=gen)
        self.w.copy_(torch.randn(self.t, 8, device="cuda", generator=gen).softmax(-1))
        for bm, d in self.free.items():
            for buf, v in zip(d, align(self.ids, bm, self.e), strict=True):
                buf.copy_(v)

    def reference(self):
        # Independent ungrouped per-request FP32, full weight precision after BF16 storage.
        # Round activations at operator boundaries, with TF32 disabled.
        a, b = [], []
        for j in range(self.t):
            ix = self.ids[j].long()
            x = self.x[j].float()
            m = torch.mv(self.w1.index_select(0, ix).float().view(-1, self.h), x).view(8, -1)
            l, r = m.bfloat16().float().chunk(2, dim=-1)
            z = (F.silu(l) * r).bfloat16().float()
            proj = torch.bmm(self.w2.index_select(0, ix).float(), z.unsqueeze(-1)).squeeze(-1)
            a.append(m)
            b.append(proj * self.w[j, :, None])
        d = torch.stack(b)
        return torch.stack(a), d, d.bfloat16().float().sum(1)

    def graph(self, key, tile):
        c = cfg(tile)
        bm = c["BLOCK_SIZE_M"]
        if key == "free" and bm not in self.free:
            self.free[bm] = align(self.ids, bm, self.e)
        fn = owner(self.t) if key == "implicit" else ops().invoke_fused_moe_triton_kernel
        if key == "ballot":
            assert self.t == 8
            fn = ballot()
        # Immutable scalar for fixed geometry. IDs remain live in the graph.
        cached = None
        if key.endswith("_cached"):
            assert self.t == 8
            k = key.removesuffix("_cached")
            assert k in ("direct", "implicit", "ballot")
            if k == "implicit":
                fn = owner(self.t)
            if k == "ballot":
                fn = ballot()
            cached = prepare(k, self.ids, c, self.e)

        def run():
            desc = (
                cached
                if cached
                else self.free[bm]
                if key == "free"
                else prepare(key, self.ids, c, self.e)
            )
            invoke(fn, self.x, self.w1, self.up, self.w, desc, False, 8, c)
            _act[(self.t * 8 * self.i // 256,)](self.up, self.mid, self.i)
            invoke(fn, self.mid, self.w2, self.down, self.w, desc, True, 1, c)
            torch.sum(self.down, dim=1, out=self.y)
            return desc

        return captured(run)

    def validate(self, pair, ref, ids, tile):
        for v in (self.up, self.mid, self.down, self.y):
            v.fill_(float("nan"))
        pair[0].replay()
        descriptor_check(pair[1], ids, cfg(tile)["BLOCK_SIZE_M"])
        return [error(x, y) for x, y in zip((self.up, self.down, self.y), ref, strict=True)]


def profile(graphs):
    # Separate CUPTI pass. Keep GPU activities only, in microseconds.
    from torch.profiler import ProfilerActivity, profile

    data = {}
    for name, g in graphs.items():
        g.replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
        data[name] = [
            (x.name, x.time_range.start, x.time_range.elapsed_us())
            for x in prof.events()
            if x.device_type == torch.autograd.DeviceType.CUDA
        ]
        if not data[name]:
            raise RuntimeError("No CUPTI measurements")
    return data


def run_shape(b, t, log, args, rng):
    e = b.e
    b.buffers(t)
    keys = arms(t, e)
    base = {"experts": e, "hidden": b.h, "width": b.i, "tokens": t}

    def emit(**kw):
        log.write(json.dumps(dict(**base, **kw), allow_nan=False) + "\n")
        log.flush()

    _, ids, seed = next(cases(e, t, 0, train=True))
    b.load(ids, seed)
    ref = b.reference()
    # Match every approach at tile 0. Independently tune per geometry at fixed budget.
    stock = prepare("stock", b.ids, cfg(0), e)
    mode = "direct" if stock[0] is None else "native"
    assert (mode == "direct") == (t * 32 <= e)
    options = [0] if args.smoke else list(range(len(TILES)))
    all_graphs = {(key, i): b.graph(key, i) for key in keys for i in options}
    checks = {f"{k}/{i}": b.validate(g, ref, ids, i) for (k, i), g in all_graphs.items()}
    trials = measure(
        {f"{k}/{i}": g[0] for (k, i), g in all_graphs.items()}, 7, rng, prime=args.prime
    )
    chosen = {k: min(options, key=lambda i: median(r[f"{k}/{i}"][0] for r in trials)) for k in keys}
    emit(
        kind="development",
        ids=ids,
        seed=seed,
        mode=mode,
        chosen=chosen,
        checks=checks,
        timing=trials,
    )
    print(base, "selected", chosen, flush=True)
    pairs = {(k, i): all_graphs[k, i] for k in keys for i in {0, chosen[k]}}
    del all_graphs
    pairs["free", 0] = b.graph("free", 0)
    if PROBE and t == 8:
        for k in ("direct", "implicit", "ballot"):
            for i in sorted({0, chosen[k]}):
                pairs[k + "_cached", i] = b.graph(k + "_cached", i)

    def sequence(key):
        for j in range(64):
            d = prepare(key, b.ids, cfg(0), e)
        return d

    meta = {
        key: captured(lambda: sequence(key), warm=1)
        for key in keys
        if key not in ("implicit", "ballot")
    }
    for tr in range(args.trials):
        tm = telemetry()
        for case, ids, seed in cases(e, t, tr):
            b.load(ids, seed)
            ref = b.reference()
            checks = {f"{k}/{i}": b.validate(g, ref, ids, i) for (k, i), g in pairs.items()}
            for key, (graph, d) in meta.items():
                graph.replay()
                descriptor_check(d, ids, 16)
            times = measure(
                {f"{k}/{i}": g[0] for (k, i), g in pairs.items()},
                args.rounds,
                rng,
                prime=args.prime,
            )
            metadata = measure({k: g[0] for k, g in meta.items()}, 7, rng, repeat=64)
            emit(
                kind="evaluation",
                trial=tr,
                case=case,
                ids=ids,
                seed=seed,
                checks=checks,
                active=len(set(sum(ids, []))),
                timing=times,
                metadata=metadata,
                sg_path=sg.select(t * 8, 16, e),
                sg_tuned=sg.select(t * 8, cfg(chosen["sg"])["BLOCK_SIZE_M"], e),
                mode=mode,
                telemetry=tm,
            )
            if args.profile and tr == 0 and case in ("trace64", "share0", "share8"):
                prof = profile({k: g[0] for (k, i), g in pairs.items() if i == 0})
                emit(kind="profile", trial=tr, case=case, activity=prof)
        print("completed", base, tr, telemetry(), flush=True)


def main(args):
    global PROBE
    PROBE = args.probe
    assert torch.cuda.get_device_capability() in ((8, 9), (8, 0), (9, 0), (10, 0))
    torch.backends.cuda.matmul.allow_tf32 = False
    native()
    rng = random.Random(2165)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), args.out.open("x") as log:
        log.write(
            json.dumps(
                dict(
                    kind="manifest",
                    vllm=VLLM,
                    sources=SOURCES,
                    sglang=sg.PIN,
                    torch=str(torch.__version__),
                    triton=triton.__version__,
                    gpu=torch.cuda.get_device_name(),
                    nvcc=subprocess.check_output(
                        [os.environ["CUDA_HOME"] + "/bin/nvcc", "--version"], text=True
                    ),
                    driver=subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv"], text=True
                    ),
                    start=telemetry(),
                    tiles=TILES,
                    argv=sys.argv,
                    bank=hashlib.sha256(BANK.read_bytes()).hexdigest(),
                )
            )
            + "\n"
        )
        for e, h, i in args.geometry:
            b = Bank(e, h, i)
            for t in args.tokens:
                run_shape(b, t, log, args, rng)
            del b
            gc.collect()
            torch.cuda.empty_cache()
        log.write(json.dumps(dict(kind="complete", end=telemetry())) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--tokens", type=int, nargs="+", default=[1, 2, 3, 4, 6, 7, 8, 9, 12, 16, 32, 64]
    )
    p.add_argument(
        "--geometry",
        type=lambda s: tuple(map(int, s.split(","))),
        nargs="+",
        default=[(256, 2048, 512)],
    )
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--prime", type=float, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--profile", action="store_true")
    ROUTES = [json.loads(x) for x in BANK.read_text().splitlines()]
    main(p.parse_args())
