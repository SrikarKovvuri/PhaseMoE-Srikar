"""T8-only projection for FlashInfer's interleaved up/gate weight layout."""
import torch
import triton
import triton.language as tl

from t8_dispatch.kernel import _votes


@triton.jit
def _packed(X, W, Y, P, Experts, DOWN: tl.constexpr,
            N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Frozen H100 stripe geometry. All 64 slots participate in owner election.
    pid = tl.program_id(0)
    task = pid // (N // BN)
    cols = pid % (N // BN) * BN + tl.arange(0, BN)
    expert = tl.load(Experts + task)
    # A padding slot owns its own zeros. Never dereference a negative expert.
    if (expert < 0) | (expert >= 256):
        tl.store(Y + task * N + cols, tl.full((BN,), 0.0, tl.bfloat16))
        return
    lo, hi, first = _votes(Experts, expert)
    if task != first:
        return
    rows = tl.arange(0, 8)
    byte = (tl.where(rows < 4, lo, hi) >> ((rows % 4) * 8).to(tl.uint32)) & 255
    bit = tl.inline_asm_elementwise(
        asm="{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
        constraints="=r,r", args=[byte], dtype=tl.int32, is_pure=True, pack=1)
    live = byte != 0
    dest = tl.where(live, rows * 8 + bit, 0)
    if DOWN:
        src = dest
        outcols = cols
    else:
        src = rows
        # CuTeDSL weights consist of [up32, gate32] pairs. Store gate first
        # for vLLM's standard activation. Never copy the model's weight bank.
        outcols = (cols // 64) * 32 + cols % 32 + tl.where(cols % 64 < 32, 512, 0)
    base = W + expert.to(tl.int64) * (K * N)
    ks = tl.arange(0, BK)
    acc = tl.full((BN, 8), 0.0, tl.float32)
    for k in range(0, K // BK):
        off = k * BK + ks
        w = tl.load(base + cols[:, None] * K + off[None, :])
        x = tl.load(X + src[:, None] * K + off[None, :])
        acc = tl.dot(w, tl.trans(x), acc=acc)
    if DOWN:
        acc *= tl.load(P + dest)[None, :]
    tl.store(Y + dest[:, None] * N + outcols[None, :],
             tl.trans(acc).to(tl.bfloat16), mask=live[:, None])


def project(x, w, y, p, ids, down):
    n, k = (2048, 512) if down else (1024, 2048)
    if (x.shape != (64 if down else 8, k) or w.shape != (256, n, k)
            or y.shape != (64, n) or ids.shape != (8, 8) or p.shape != (8, 8)
            or ids.dtype != torch.int32 or p.dtype != torch.float32
            or any(t.dtype != torch.bfloat16 for t in (x, w, y))
            or not x.is_cuda or any(t.device != x.device or not t.is_contiguous()
                                   for t in (x, w, y, p, ids))):
        raise ValueError("Unsupported packed projection")
    return _packed[(64 * (n // 64),)](x, w, y, p, ids, down, n, k, 64, 128,
                                        num_warps=4, num_stages=4)


def execute(x, w1, w2, p, ids, output):
    """Called only for native FusedTopKRouter, TP1, no EP, ordinary BF16 SiLU."""
    from vllm import _custom_ops as ops
    up = x.new_empty((64, 1024))
    mid = x.new_empty((64, 512))
    down = x.new_empty((64, 2048))
    project(x, w1, up, p, ids, False)
    torch.ops._C.silu_and_mul(mid, up)
    project(mid, w2, down, p, ids, True)
    ops.moe_sum(down.view(8, 8, 2048), output)

