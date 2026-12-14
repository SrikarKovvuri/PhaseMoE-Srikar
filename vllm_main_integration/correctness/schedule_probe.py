"""Measure and falsify the native-layout candidate through the patched production operator."""

import argparse
import importlib.metadata as md
import importlib.util
import itertools
from pathlib import Path

import torch
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size as new
from vllm.model_executor.layers.fused_moe.small_align import small_align, supports_small_align

from retest_vllm.common import measure
from router_generated_schedule.measure import graph, runfile
from router_generated_schedule.producers import write_schedule

BASE = Path(md.distribution("vllm").locate_file("vllm/model_executor/layers/fused_moe"))
spec = importlib.util.spec_from_file_location(
    "untouched_wheel_alignment", BASE / "moe_align_block_size.py"
)
stock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stock)


def routes(t, shape, seed):
    rng = torch.Generator().manual_seed(seed)
    random = torch.rand(t, 64, generator=rng).argsort()[:, :8].contiguous()
    all_ids = torch.arange(8).expand(t, 8).clone()
    if shape == "shared":
        matrix = all_ids
    elif shape == "spread":
        matrix = torch.arange(t * 8).reshape(t, 8) % 64
    elif shape == "duplicate":
        matrix = torch.zeros_like(all_ids)
    elif shape == "sentinel":
        matrix = random
        matrix.flatten()[::3] = -1
        matrix.flatten()[1::5] = 64
    elif shape == "empty":
        matrix = torch.full_like(all_ids, -1)
    else:
        matrix = random
    return matrix.to("cuda", torch.int32)


def buffers(ids, bm):
    n = ids.numel()
    cap = n + 64 * (bm - 1)
    if n < 64:
        cap = min(n * bm, cap)
    return tuple(ids.new_empty(size, dtype=torch.int32) for size in (cap, (cap + bm - 1) // bm, 1))


def oracle(ids, bm, values):
    rows, owners, count = [a.cpu().tolist() for a in values]
    flat = ids.cpu().reshape(-1).tolist()
    gold_rows, gold_owners = [], []
    for e in range(64):
        slots = [i for i, x in enumerate(flat) if x == e]
        tiles = (len(slots) + bm - 1) // bm
        gold_rows.extend(slots + [len(flat)] * (tiles * bm - len(slots)))
        gold_owners.extend([e] * tiles)
    assert count == [len(gold_rows)]
    assert owners[: len(gold_owners)] == gold_owners
    assert rows[: count[0]] == gold_rows
    assert all(r == len(flat) for r in rows[count[0] :])
    assert all(r == -1 for r in owners[len(gold_owners) :])


def same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def validate(out):
    candidates = ["random", "shared", "spread", "duplicate", "sentinel", "empty"]
    for t, bm in itertools.product((1, 2, 3, 4, 5, 6, 7, 8), (16, 32)):
        ids = routes(t, "random", 26)
        output = buffers(ids, bm)
        g, _ = graph(lambda: small_align(ids, bm, *output))
        for scheme in candidates:
            ids.copy_(routes(t, scheme, 19 + t))
            for a in output:
                a.fill_(-8941)
            g.replay()
            oracle(ids, bm, output)
            ref = stock.moe_align_block_size(ids, bm, 64)
            got = new(ids, bm, 64)
            assert same(ref, got) and same(ref, output)
            out["stress"].append(dict(t=t, bm=bm, scheme=scheme, exact=True, changed_graph=True))
    for mode in (
        "9",
        "12",
        "16",
        "17",
        "24",
        "32",
        "64",
        "128",
        "noncontiguous",
        "int64",
        "topk4",
        "bm64",
        "map",
        "ignore",
        "scatter",
        "mapped_scatter",
        "E32",
        "padded",
    ):
        t = int(mode) if mode.isdigit() else 4
        ids = routes(t, "random", 72)
        kw = {}
        bm, e = 16, 64
        if mode == "noncontiguous":
            ids = ids.T.contiguous().T
        if mode == "int64":
            ids = ids.long()
        if mode == "topk4":
            ids = ids[:, :4].contiguous()
        if mode == "bm64":
            bm = 64
        if mode == "E32":
            e = 32
            ids = ids % 32
        if mode in ("map", "mapped_scatter"):
            kw["expert_map"] = torch.arange(64, device="cuda", dtype=torch.int32)
            kw["expert_map"][::2] = -1
        if mode in ("ignore", "mapped_scatter"):
            kw["ignore_invalid_experts"] = True
        if mode in ("scatter", "mapped_scatter"):
            kw["return_scatter_idx"] = True
        if mode == "padded":
            kw["pad_sorted_ids"] = True
        if mode == "noncontiguous":
            messages = []
            for fn in (stock.moe_align_block_size, new):
                try:
                    fn(ids, bm, e, **kw)
                except RuntimeError as err:
                    messages.append(str(err))
            assert len(messages) == 2 and messages[0] == messages[1]
            assert "must be contiguous" in messages[0]
            out["fallback"].append(dict(case=mode, eligible=False, native_error=messages[0]))
            continue
        expected = stock.moe_align_block_size(ids, bm, e, **kw)
        got = new(ids, bm, e, **kw)
        eligible = supports_small_align(
            ids,
            bm,
            e,
            kw.get("expert_map"),
            got[3] if len(got) > 3 else None,
            kw.get("ignore_invalid_experts", False),
        )
        assert eligible == (mode == "padded")
        if t <= 8:
            assert same(expected, got)
        else:
            # Large-shape stock alignment can atomically permute slots in a tile.
            assert same(expected[1:], got[1:]) and torch.equal(
                expected[0].sort().values, got[0].sort().values
            )
        out["fallback"].append(dict(case=mode, eligible=eligible, exact=same(expected, got)))


def historical(ids, bm):
    out = buffers(ids, bm)
    write_schedule(ids, *out, bm=bm)
    return out


def benchmark(out, rounds):
    for t in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 32, 64, 128):
        for seed in range(5, 10):
            ids = routes(t, "random", seed)
            jobs = {
                "native": lambda: stock.moe_align_block_size(ids, 16, 64),
                "branch": lambda: new(ids, 16, 64),
            }
            if t <= 8:
                jobs["historical"] = lambda: historical(ids, 16)
                assert same(jobs["native"](), jobs["historical"]())
            out["rows"].append(
                dict(tokens=t, seed=seed, timing=measure(jobs, seed + 13 * t, rounds=rounds))
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stress-only", action="store_true")
    parser.add_argument("--rounds", type=int, default=50)
    args = parser.parse_args()
    with runfile(args.out, "Actual patched vLLM schedule construction") as data:
        data.update(stress=[], fallback=[], rows=[])
        validate(data)
        if not args.stress_only:
            benchmark(data, args.rounds)
