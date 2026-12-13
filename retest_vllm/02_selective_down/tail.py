"""Narrow hooks preserve the public operator's allocation policy and first projection."""

from contextlib import contextmanager

import torch
import triton.language as tl

from router_generated_schedule import native
from router_generated_schedule.arms import Arm

from .kernels import classify, finish


@contextmanager
def intercept(ids, weights, p, mode, bn):
    op = native._runtime()[0]
    original_dispatch = op.dispatch_fused_moe_kernel
    original_combine = op.ops.moe_sum
    active = {}

    def dispatch(*args, **kwargs):
        if args[11] != 1 or mode == "stock":
            return original_dispatch(*args, **kwargs)
        operands = list(args)
        active["act"] = operands[0]
        owners, flags = classify(ids, operands[8], mode)
        active["flags"] = flags
        operands[8] = owners
        return original_dispatch(*operands, **kwargs)

    def combine(y, out):
        if mode == "stock":
            return original_combine(y, out)
        finish(mode, active["act"], weights, p, ids, active["flags"], y, out, bn)

    try:
        op.dispatch_fused_moe_kernel = dispatch
        op.ops.moe_sum = combine
        yield
    finally:
        op.dispatch_fused_moe_kernel = original_dispatch
        op.ops.moe_sum = original_combine


def full(x, w, cfg, router, mode, bn):
    arm = Arm(x, *w, "native" if router == "N" else "D", cfg)

    def call():
        _, p, ids, assignment = arm.producer(prepare=False)
        with intercept(ids, w[1], p, mode, bn):
            return native.experts(
                x,
                *w[:2],
                p,
                ids,
                cfg,
                "prepared" if assignment is not None else "passthrough",
                assignment,
            )

    return call


class Stage:
    """FC2 + combine starts with an actual rounded SwiGLU tensor; allocate down/out each call."""

    def __init__(self, x, w, p, ids, cfg):
        self.x, self.w, self.p, self.ids, self.cfg = x, w, p, ids, cfg
        self.gate = x.new_empty((8, 8, 2048))
        self.act = x.new_empty((64, 1024))
        self.refresh()

    def refresh(self):
        op = native._runtime()[0]
        prepared = native.prepare_assignment(self.ids, self.cfg)
        if hasattr(self, "assignment"):
            for dest, src in zip(self.assignment, prepared):
                dest.copy_(src)
        else:
            self.assignment = prepared
        self.kw = dict(
            A_scale=None,
            B_scale=None,
            topk_weights=self.p,
            sorted_token_ids=self.assignment[0],
            expert_ids=self.assignment[1],
            num_tokens_post_padded=self.assignment[2],
            config=self.cfg,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )
        op.invoke_fused_moe_triton_kernel(
            self.x, self.w[0], self.gate, top_k=8, mul_routed_weight=False, **self.kw
        )
        op.apply_moe_activation(op.MoEActivation.SILU, self.act, self.gate.flatten(0, 1))

    def reference(self):
        down = self.x.new_empty((8, 8, 2048), dtype=torch.float32)
        for e in self.ids.unique().tolist():
            t, k = torch.where(self.ids == e)
            row = torch.nn.functional.linear(self.act[t * 8 + k].float(), self.w[1][e].float())
            down[t, k] = row * self.p[t, k, None]
        return down.sum(1)

    def run(self, mode, bn):
        op = native._runtime()[0]
        down = self.x.new_empty((8, 8, 2048))
        out = torch.empty_like(self.x)
        kw = dict(self.kw)
        if mode != "stock":
            kw["expert_ids"], flags = classify(self.ids, kw["expert_ids"], mode)
        op.invoke_fused_moe_triton_kernel(
            self.act, self.w[1], down, top_k=1, mul_routed_weight=True, **kw
        )
        if mode == "stock":
            op.ops.moe_sum(down, out)
        else:
            finish(mode, self.act, self.w[1], self.p, self.ids, flags, down, out, bn)
        return out
