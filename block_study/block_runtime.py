"""Complete supplied-routing block with static workspaces and historical grouped arithmetic."""
# ruff: noqa: E402

import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "investigation"))
import bootstrap  # noqa: E402,F401
import torch
import triton
from phasemoe.triton_backend import KernelConfig, _combine, _down, _gate_up
from workloads import make_route, real_routes

from phasemoe.config import MoEConfig
from phasemoe.reference import ExpertWeights
from phasemoe.routing import PackedRouting

CONFIG = MoEConfig()
TILES = [
    KernelConfig(block_m=m, block_n=n, block_k=k, num_warps=w, combine_n=c)
    for m, n, k, w, c in [
        (16, 64, 32, 4, 32),
        (16, 64, 64, 4, 64),
        (16, 128, 32, 4, 64),
        (16, 128, 64, 4, 128),
        (16, 128, 64, 8, 128),
        (16, 256, 32, 4, 128),
        (32, 64, 64, 4, 64),
        (32, 128, 32, 4, 128),
        (32, 128, 64, 8, 128),
    ]
]
ANCHORS = (1, 8, 32, 128, 512, 2048)


def anchor(t):
    import math

    return min(ANCHORS, key=lambda a: abs(math.log2(t / a)))


def weights(seed=1):
    return ExpertWeights.random(CONFIG, seed=seed, dtype=torch.bfloat16, device="cuda")


def inputs(t, seed):
    return torch.randn(t, 2048, generator=torch.Generator().manual_seed(seed + 2)).to(
        "cuda", torch.bfloat16
    )


def route_for(t, kind, seed):
    if "/" in kind:
        return next(r for name, r, _ in real_routes() if name == kind)
    return make_route(
        CONFIG, t, {"max": "active_8", "min": "balanced", "random": "uniform"}.get(kind, kind), seed
    )


class TorchPack:
    """Preallocate PyTorch sort/scatter/scan outputs, arange, ones, and leading zero."""

    def __init__(self, ids, bm):
        self.ids = ids.view(-1)
        self.bm = bm

        def buf(n):
            return torch.empty(n, device=ids.device, dtype=torch.long)

        a = ids.numel()
        self.packed = PackedRouting(buf(a), buf(a), buf(64), buf(65))
        self.ends = buf(64)
        self.values, self.temp = buf(a), buf(64)
        self.arange = torch.arange(a, device=ids.device)
        self.ones = torch.ones_like(self.arange)
        self.packed.offsets[0].zero_()

    def run(self):
        p = self.packed
        torch.sort(self.ids, stable=True, out=(self.values, p.assignment_ids))
        p.inverse.scatter_(0, p.assignment_ids, self.arange)
        p.counts.zero_().scatter_add_(0, self.ids, self.ones)
        torch.cumsum(p.counts, 0, out=p.offsets[1:])
        torch.add(p.counts, self.bm - 1, out=self.temp)
        self.temp.floor_divide_(self.bm)
        torch.cumsum(self.temp, 0, out=self.ends)


class Block:
    def __init__(self, x, w, r, cfg, metadata=None):
        if metadata is None:
            self.pack = TorchPack(r.expert_ids, cfg.block_m)
            p, ends, prep = self.pack.packed, self.pack.ends, self.pack.run
        else:
            (p, ends), prep = metadata
        self.metadata = prep
        self.packed, self.ends = p, ends
        a, t = r.expert_ids.numel(), r.num_tokens
        h, i = x.shape[1], w.down.shape[1]
        self.hidden, self.proj, self.out = x.new_empty(a, i), x.new_empty(a, h), torch.empty_like(x)
        m, n, k = cfg.block_m, cfg.block_n, cfg.block_k
        cap = triton.cdiv(a, m) + 63
        opt = dict(num_warps=cfg.num_warps)
        self.gate = partial(
            _gate_up[(cap, triton.cdiv(i, n))],
            x,
            w.gate,
            w.up,
            p.assignment_ids,
            p.offsets,
            ends,
            self.hidden,
            h,
            i,
            64,
            8,
            64,
            m,
            n,
            k,
            **opt,
        )
        self.down = partial(
            _down[(cap, triton.cdiv(h, n))],
            self.hidden,
            w.down,
            p.offsets,
            ends,
            self.proj,
            h,
            i,
            64,
            64,
            0,
            m,
            n,
            k,
            **opt,
        )
        self.combine = partial(
            _combine[(t, triton.cdiv(h, cfg.combine_n))],
            self.hidden,
            w.down,
            self.proj,
            r.expert_ids,
            r.weights,
            p.inverse,
            p.counts,
            self.out,
            h,
            i,
            8,
            0,
            False,
            cfg.combine_n,
            cfg.combine_k,
            **opt,
        )

    def compute(self):
        self.gate()
        self.down()
        self.combine()
        return self.out

    def run(self):
        self.metadata()
        return self.compute()
