"""Routed calls from X through the public expert allocation policy and paired controls."""

import torch

from . import native
from .packed import build_packed_invoke, packed_assignment
from .producers import produce, write_schedule


class Arm:
    def __init__(self, x, w1, w2, router, method, cfg, packed_invoke=None):
        self.x, self.w1, self.w2, self.router = x, w1, w2, router
        self.method = method
        self.cfg = cfg
        self.actual_cfg = cfg if cfg is not None else native.get_config(len(x))
        self.bm = self.actual_cfg["BLOCK_SIZE_M"]
        self.parallel = method.endswith("_parallel")
        self.base = method.removesuffix("_parallel")
        self.force_group = self.base.endswith("_group")
        self.base = self.base.removesuffix("_group")
        self.packed = self.base in ("P0", "P1", "free_packed")
        self.reader = packed_invoke if self.packed else None
        if self.packed and self.reader is None:
            self.reader = build_packed_invoke()
        self.free = self.base.startswith("free")
        if self.free:
            logits = native.project(x, router)
            self.p, self.i = native.select(x, logits)
            if self.packed:
                words = self.i.new_empty((64,))
                write_schedule(self.i, words=words, bm=self.bm)
                self.prepared = packed_assignment(words)
            else:
                self.prepared = native.prepare_assignment(self.i, self.actual_cfg)

    def producer(self, *, prepare=True, diagnostic=False):
        x, base = self.x, self.base
        if self.free:
            return None, self.p, self.i, self.prepared
        if base in ("A", "native"):
            logits = native.project(x, self.router)
            p, ids = native.select(x, logits)
            assignment = (
                native.prepare_assignment(ids, self.actual_cfg, grouped=self.force_group)
                if prepare
                else None
            )
            return logits, p, ids, assignment
        if base == "B":
            logits = native.project(x, self.router)
        else:
            # Single-CTA fused calls use this pointer only for diagnostic logit materialization.
            logits = x.new_empty((len(x), 64)) if diagnostic or self.parallel else x
        p = x.new_empty((len(x), 8), dtype=torch.float32)
        ids = x.new_empty((len(x), 8), dtype=torch.int32)
        assignment = (
            native.allocate_assignment(ids, self.actual_cfg) if base in ("B", "D") else None
        )
        words = ids.new_empty((64,)) if self.packed else None
        produce(
            base,
            x,
            self.router,
            logits,
            p,
            ids,
            *(assignment or ()),
            words=words,
            bm=self.bm,
            parallel=self.parallel,
            diagnostic=diagnostic,
        )
        if self.packed:
            assignment = packed_assignment(words)
        elif base == "C" and prepare:
            assignment = native.prepare_assignment(ids, self.actual_cfg, grouped=self.force_group)
        return logits, p, ids, assignment

    def full(self):
        base = self.base
        _, p, ids, assignment = self.producer(prepare=self.force_group)
        variant = "untouched" if base == "native" else "passthrough"
        if self.packed:
            variant = "packed"
        elif assignment is not None:
            variant = "prepared"
        return native.experts(
            self.x,
            self.w1,
            self.w2,
            p,
            ids,
            self.cfg,
            variant=variant,
            assignment=assignment,
            invoke=self.reader,
        )


def methods(t, *, diagnostics=False):
    result = ["native", "A", "C", "C_parallel"]
    if t >= 3:
        result.extend(["B", "D", "D_parallel"])
    if t == 8:
        result.extend(["P0", "P1", "P0_parallel", "P1_parallel"])
    if diagnostics:
        result += ["free_native"]
        if t == 8:
            result += ["free_packed"]
        if t == 2:
            result += ["A_group", "B_group", "C_group", "D_group"]
    return result
