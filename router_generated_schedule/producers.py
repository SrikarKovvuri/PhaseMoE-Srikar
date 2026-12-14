"""Small OLMoE router producers with grouped or compact schedule writes on the caller's stream."""

import triton
import triton.language as tl


@triton.jit
def _write(
    slots,
    Sorted,
    Owners,
    Padded,
    Words,
    T: tl.constexpr,
    BM: tl.constexpr,
    R: tl.constexpr,
    CAP: tl.constexpr,
    NCAP: tl.constexpr,
    OCAP: tl.constexpr,
    NOCAP: tl.constexpr,
    FORMAT: tl.constexpr,
):
    token = tl.arange(0, R)
    e = tl.arange(0, slots.shape[1])
    if FORMAT == 2:
        # Only expert e writes word e. Invalid tokens have zero fields.
        bits = slots.to(tl.uint32) << ((token % 8) * 4)[:, None]
        tl.store(Words + e, tl.sum(bits, 0))
    elif FORMAT == 1:
        valid = slots > 0
        counts = tl.sum(valid.to(tl.int32), 0)
        tiles = (counts + BM - 1) // BM
        first = tl.cumsum(tiles, 0) - tiles
        rank = tl.cumsum(valid.to(tl.int32), 0) - 1
        # Initialize holes and tails before assigning the unique live positions.
        s = tl.arange(0, NCAP)
        o = tl.arange(0, NOCAP)
        tl.store(Sorted + s, T * 8, s < CAP)
        tl.store(Owners + o, -1, o < OCAP)
        tl.debug_barrier()
        tl.store(Sorted + first[None, :] * BM + rank, token[:, None] * 8 + slots - 1, valid)
        # T<=8 and native tile heights are >= 8, so each active expert owns one row tile.
        tl.store(Owners + first, e, counts > 0)
        tl.store(Padded, tl.sum(tiles, 0) * BM)


@triton.jit
def _select(logits, Probs, Ids, T: tl.constexpr, R: tl.constexpr):
    token = tl.arange(0, R)
    e = tl.arange(0, 64)
    logits = logits.to(tl.float32)
    exp = tl.exp(logits - tl.max(logits, 1)[:, None])
    prob = exp / tl.sum(exp, 1)[:, None]
    remainder = prob
    slots = tl.full((R, 64), 0, tl.int32)
    for s in tl.static_range(8):
        largest = tl.max(remainder, 1)
        matches = remainder == largest[:, None]
        idx = tl.min(tl.where(matches, e[None, :], 64), 1)
        win = e[None, :] == idx[:, None]
        tl.store(Ids + token * 8 + s, idx, token < T)
        tl.store(Probs + token * 8 + s, largest, token < T)
        slots = tl.where(win & (token < T)[:, None], s + 1, slots)
        remainder = tl.where(win, -float("inf"), remainder)
    return slots


@triton.jit
def _router(
    X,
    Gate,
    Logits,
    Probs,
    Ids,
    Sorted,
    Owners,
    Padded,
    Words,
    T: tl.constexpr,
    BM: tl.constexpr,
    CAP: tl.constexpr,
    NCAP: tl.constexpr,
    OCAP: tl.constexpr,
    NOCAP: tl.constexpr,
    PROJECT: tl.constexpr,
    FORMAT: tl.constexpr,
    BK: tl.constexpr,
    DIAGNOSTIC: tl.constexpr,
):
    token = tl.arange(0, 16)
    e = tl.arange(0, 64)
    if PROJECT:
        k = tl.arange(0, BK)
        acc = tl.full((16, 64), 0, tl.float32)
        for chunk in range(0, 2048 // BK):
            h = chunk * BK + k
            x = tl.load(X + token[:, None] * 2048 + h[None, :], token[:, None] < T, 0)
            gate = tl.load(Gate + e[:, None] * 2048 + h[None, :])
            acc = tl.dot(x, tl.trans(gate), acc)
        # Match the BF16 output of the unfused linear before the FP32 softmax.
        logits = acc.to(tl.bfloat16)
        if DIAGNOSTIC:
            tl.store(Logits + token[:, None] * 64 + e[None, :], logits, token[:, None] < T)
    else:
        logits = tl.load(Logits + token[:, None] * 64 + e[None, :], token[:, None] < T, 0)
    slots = _select(logits, Probs, Ids, T, 16)
    _write(slots, Sorted, Owners, Padded, Words, T, BM, 16, CAP, NCAP, OCAP, NOCAP, FORMAT)


@triton.jit
def _parallel_project(X, Gate, Logits, T: tl.constexpr, BK: tl.constexpr):
    # Sixteen output experts per CTA; each CTA owns its own complete K reduction.
    token = tl.arange(0, 16)
    e = tl.program_id(0) * 16 + tl.arange(0, 16)
    k = tl.arange(0, BK)
    acc = tl.full((16, 16), 0, tl.float32)
    for chunk in range(0, 2048 // BK):
        h = chunk * BK + k
        x = tl.load(X + token[:, None] * 2048 + h[None, :], token[:, None] < T, 0)
        gate = tl.load(Gate + e[:, None] * 2048 + h[None, :])
        acc = tl.dot(x, tl.trans(gate), acc)
    tl.store(Logits + token[:, None] * 64 + e[None, :], acc.to(tl.bfloat16), token[:, None] < T)


@triton.jit
def _separate(
    Ids,
    Sorted,
    Owners,
    Padded,
    Words,
    T: tl.constexpr,
    BM: tl.constexpr,
    CAP: tl.constexpr,
    NCAP: tl.constexpr,
    OCAP: tl.constexpr,
    NOCAP: tl.constexpr,
    FORMAT: tl.constexpr,
    EXPERTS: tl.constexpr = 64,
):
    token = tl.arange(0, 8)
    e = tl.arange(0, EXPERTS)
    slots = tl.full((8, EXPERTS), 0, tl.int32)
    for s in tl.static_range(8):
        eid = tl.load(Ids + token * 8 + s, token < T, EXPERTS)
        slots = tl.where(eid[:, None] == e[None, :], s + 1, slots)
    _write(slots, Sorted, Owners, Padded, Words, T, BM, 8, CAP, NCAP, OCAP, NOCAP, FORMAT)


def produce(
    variant,
    x,
    router_weight,
    logits,
    weights,
    ids,
    sorted_ids=None,
    owners=None,
    padded=None,
    words=None,
    *,
    bm=16,
    parallel=False,
    diagnostic=False,
    block_k=64,
    num_warps=4,
):
    """Submit into supplied static tensors. All shape checks use host-known metadata.

    B consumes native logits. C leaves native assignment to the caller. P0 includes its
    separate writer. The parallel variant uses a separate logits merge/selection kernel.
    diagnostic=True additionally saves fused logits for correctness and stays outside timing.
    """
    t = x.shape[0]
    if not 1 <= t <= 8 or x.shape != (t, 2048) or router_weight.shape != (64, 2048):
        raise ValueError("Expected 1..8 tokens, H=2048, and 64 router rows")
    if variant not in ("B", "C", "D", "P0", "P1"):
        raise ValueError(f"Unknown router variant {variant}")
    if not all(v.is_contiguous() for v in (x, router_weight, logits, weights, ids)):
        raise ValueError("Expected contiguous router tensors")
    if variant in ("B", "D"):
        if bm < t or sorted_ids is None or owners is None or padded is None:
            raise ValueError("Native schedule requires all buffers and a tile covering each expert")
        if sorted_ids.numel() < t * 8 * bm or owners.numel() < t * 8 or padded.numel() != 1:
            raise ValueError("Native assignment buffers cannot cover the worst-case live schedule")
    if variant in ("P0", "P1") and (t != 8 or words is None or words.numel() != 64):
        raise ValueError("Packed producers use T=8 and 64 output words")
    cap = sorted_ids.numel() if sorted_ids is not None else 1
    ocap = owners.numel() if owners is not None else 1
    ptrs = tuple(v if v is not None else ids for v in (sorted_ids, owners, padded, words))
    dims = (t, bm, cap, triton.next_power_of_2(cap), ocap, triton.next_power_of_2(ocap))
    fmt = 1 if variant in ("B", "D") else (2 if variant == "P1" else 0)
    project = variant != "B"
    if project and parallel:
        _parallel_project[(4,)](x, router_weight, logits, t, block_k, num_warps=num_warps)
    _router[(1,)](
        x,
        router_weight,
        logits,
        weights,
        ids,
        *ptrs,
        *dims,
        project and not parallel,
        fmt,
        block_k,
        diagnostic,
        num_warps=num_warps,
    )
    if variant == "P0":
        _separate[(1,)](ids, *ptrs, *dims, 2, num_warps=num_warps)


def write_schedule(ids, sorted_ids=None, owners=None, padded=None, words=None, *, bm=16):
    """Standalone metadata writer for poisoned-buffer and schedule-only controls."""
    t = ids.shape[0]
    compact = words is not None
    if compact:
        if t != 8 or words.numel() != 64:
            raise ValueError("Compact output requires T=8")
    else:
        if t > bm or t > 8 or any(v is None for v in (sorted_ids, owners, padded)):
            raise ValueError("Missing native buffers or unsupported tile size")
        if sorted_ids.numel() < t * 8 * bm or owners.numel() < t * 8 or padded.numel() != 1:
            raise ValueError("Native assignment buffers cannot cover the worst-case live schedule")
    cap = sorted_ids.numel() if sorted_ids is not None else 1
    ocap = owners.numel() if owners is not None else 1
    ptrs = tuple(v if v is not None else ids for v in (sorted_ids, owners, padded, words))
    _separate[(1,)](
        ids,
        *ptrs,
        t,
        bm,
        cap,
        triton.next_power_of_2(cap),
        ocap,
        triton.next_power_of_2(ocap),
        2 if compact else 1,
        num_warps=4,
    )
