"""Classify singleton rows and keep every weighted intermediate in native BF16 slot order."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["divert"])
def _classify(IDS, OWNERS, HEAVY, FLAGS, divert):
    pos = tl.arange(0, 64)
    ids = tl.load(IDS + pos)
    hist = tl.histogram(ids, 64)
    owners = tl.load(OWNERS + pos)
    count = tl.gather(hist, tl.minimum(63, tl.maximum(owners, 0)), 0)
    slot_count = tl.gather(hist, ids, 0)
    # All variants execute the identical classifier binary. The device-visible control
    # clears only the final diversion decisions, preserving the measured histogram work.
    tl.store(HEAVY + pos, tl.where((divert != 0) & (count == 1), -1, owners))
    tl.store(FLAGS + pos, (slot_count == 1) & (divert != 0))


@triton.jit
def _weighted_row(A, W, P, slot, e, cols, BN: tl.constexpr):
    k = tl.arange(0, 1024)
    a = tl.load(A + slot * 1024 + k).to(tl.float32)
    weights = tl.load(W + (e.to(tl.int64) * 2048 + cols[:, None]) * 1024 + k[None, :])
    acc = tl.sum(weights.to(tl.float32) * a[None, :], 1)
    return (acc * tl.load(P + slot)).to(tl.bfloat16)


@triton.jit
def _singleton(A, W, P, IDS, FLAGS, Y, BN: tl.constexpr):
    slot = tl.program_id(0)
    if tl.load(FLAGS + slot) == 0:
        return
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    row = _weighted_row(A, W, P, slot, tl.load(IDS + slot), cols, BN)
    tl.store(Y + slot * 2048 + cols, row)


@triton.jit
def _combine(A, W, P, IDS, FLAGS, Y, OUT, FUSE: tl.constexpr, BN: tl.constexpr):
    t = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BN,), 0, tl.float32)
    for i in range(8):
        slot = t * 8 + i
        if FUSE and tl.load(FLAGS + slot) != 0:
            row = _weighted_row(A, W, P, slot, tl.load(IDS + slot), cols, BN)
        else:
            row = tl.load(Y + slot * 2048 + cols)
        acc += row.to(tl.float32)
    tl.store(OUT + t * 2048 + cols, acc.to(tl.bfloat16))


def classify(ids, owners, mode):
    if ids.shape != (8, 8) or owners.shape != (64,):
        raise ValueError((ids.shape, owners.shape))
    heavy, flags = torch.empty_like(owners), torch.empty_like(ids, dtype=torch.uint8)
    _classify[(1,)](ids, owners, heavy, flags, int(mode != "control"))
    return heavy, flags


def finish(mode, act, weights, p, ids, flags, y, out, bn):
    if mode == "separate":
        _singleton[(64, 2048 // bn)](act, weights, p, ids, flags, y, bn)
    _combine[(8, 2048 // bn)](act, weights, p, ids, flags, y, out, mode in ("fused", "control"), bn)
