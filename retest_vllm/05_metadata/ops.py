"""Pinned vLLM projection hooks for schedule and grouped launch experiments."""

import torch
import triton
import triton.language as tl

from router_generated_schedule import native
from router_generated_schedule.arms import Arm
from router_generated_schedule.producers import write_schedule


@triton.jit
def _partition(
    Sorted,
    Owners,
    Count,
    Heavy,
    Light,
    N: tl.constexpr,
    BM: tl.constexpr,
    CAP: tl.constexpr,
    B: tl.constexpr,
    THRESHOLD: tl.constexpr,
):
    tile = tl.arange(0, B)
    used = tile * BM < tl.load(Count)
    own = tl.load(Owners + tile, (tile < CAP) & used, -1)
    # BM >= T. One expert occupies one tile; row THRESHOLD exists only for heavy experts.
    row = tl.load(Sorted + tile * BM + THRESHOLD, (tile < CAP) & used, N)
    heavy = row < N
    tl.store(Heavy + tile, tl.where(heavy, own, -1), tile < CAP)
    tl.store(Light + tile, tl.where(heavy, -1, own), tile < CAP)


class Hook:
    """FC1 and FC2 always invoke the original compiled BF16 vLLM reader."""

    def __init__(self, mode="stock", expert_bound=None, buckets=None):
        self.mode, self.expert_bound, self.buckets = mode, expert_bound, buckets
        self.invoke = native._runtime()[0].invoke_fused_moe_triton_kernel
        self.side = torch.cuda.Stream() if mode == "parallel" else None

    def __call__(
        self,
        A,
        B,
        C,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        top_k,
        config,
        *args,
        **kwargs,
    ):
        def launch(output, sorted_ids, owners, count, cfg):
            return self.invoke(
                A,
                B,
                output,
                A_scale,
                B_scale,
                topk_weights,
                sorted_ids,
                owners,
                count,
                mul_routed_weight,
                top_k,
                cfg,
                *args,
                **kwargs,
            )

        ids, owners, count = sorted_token_ids, expert_ids, num_tokens_post_padded
        bm = config["BLOCK_SIZE_M"]
        if self.mode in ("bounded", "oracle_grid"):
            t = A.size(0) if top_k == 8 else A.size(0) // 8
            # Each expert accepts at most one assignment per token. 'bounded' is universally
            # safe without inspecting the route. 'oracle_grid' receives a declared free bound.
            tiles = 64 * triton.cdiv(t, bm) if self.mode == "bounded" else self.expert_bound
            ids = ids[: tiles * bm]
        if top_k == 8 or self.mode in ("stock", "bounded", "oracle_grid"):
            return launch(C, ids, owners, count, config)
        if self.mode == "buckets":
            for desc, cfg in self.buckets:
                launch(C, *desc, cfg)
            return
        if self.mode not in ("serial", "parallel"):
            raise KeyError(self.mode)
        heavy, light = torch.empty_like(owners), torch.empty_like(owners)
        _partition[(1,)](
            ids,
            owners,
            count,
            heavy,
            light,
            A.size(0),
            bm,
            owners.numel(),
            triton.next_power_of_2(owners.numel()),
            1,
        )
        a, b = torch.empty_like(C), torch.empty_like(C)
        if self.side is None:
            launch(a, ids, heavy, count, config)
            launch(b, ids, light, count, config)
        else:
            main = torch.cuda.current_stream()
            self.side.wait_stream(main)
            with torch.cuda.stream(self.side):
                launch(b, ids, light, count, config)
            launch(a, ids, heavy, count, config)
            main.wait_stream(self.side)
        # The stock -1 owner path writes exact zeros for nonowned valid slots. Each addition
        # has one zero operand, and the original vLLM top-8 reduction follows this kernel.
        torch.add(a, b, out=C)


def routed(x, weights, cfg, routing, hook):
    w1, w2, wr = weights
    arm = Arm(x, w1, w2, wr, "D" if routing == "fused" else "native", cfg)

    def full():
        _, p, ids, desc = arm.producer(prepare=False)
        if routing == "special":
            desc = native.allocate_assignment(ids, cfg)
            write_schedule(ids, *desc, bm=cfg["BLOCK_SIZE_M"])
        return native.experts(
            x,
            w1,
            w2,
            p,
            ids,
            cfg,
            variant="prepared" if desc is not None else "passthrough",
            assignment=desc,
            invoke=hook,
        )

    return full


def invoke(hook, x, weight, out, p, desc, cfg, *, gate=False):
    hook(
        x,
        weight,
        out,
        None,
        None,
        p,
        *desc,
        not gate,
        8 if gate else 1,
        cfg,
        tl.bfloat16,
        False,
        False,
        False,
        False,
        False,
    )


def intermediate(x, weights, p, assignment, cfg):
    op = native._runtime()[0]
    gate = x.new_empty((len(x), 8, 2048))
    act = x.new_empty((len(x) * 8, 1024))
    invoke(op.invoke_fused_moe_triton_kernel, x, weights[0], gate, p, assignment, cfg, gate=True)
    op.apply_moe_activation(op.MoEActivation.SILU, act, gate.flatten(0, 1))
    return act


def stage(x, weights, p, desc, cfg, act, hook):
    out = x.new_empty((len(x), 8, 2048))

    def fn():
        invoke(hook, act, weights[1], out, p, desc, cfg)
        return out

    return fn, out
