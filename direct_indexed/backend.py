"""One routing assignment owns each direct BF16 matrix tile."""
# The historical kernel package is selected by block_runtime's bootstrap.
# ruff: noqa: E402, E741

import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "block_study"))
from block_runtime import TorchPack  # noqa: E402

# isort: split

import torch
import triton
import triton.language as tl
from phasemoe.triton_backend import _combine, _down, _gate_up


@triton.jit
def _direct_gate_up(
    X,
    Gate,
    Up,
    Ids,
    PackedAssignments,
    Hidden,
    H: tl.constexpr,
    I: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PACKED: tl.constexpr,
    COLUMNS_FIRST: tl.constexpr,
):
    if COLUMNS_FIRST:
        row = tl.program_id(1)
        column_tile = tl.program_id(0)
    else:
        row = tl.program_id(0)
        column_tile = tl.program_id(1)
    if PACKED:
        assignment = tl.load(PackedAssignments + row).to(tl.int32)
    else:
        assignment = row
    expert = tl.load(Ids + assignment).to(tl.int32)
    token = assignment // TOP_K
    ns = column_tile * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    rs = tl.arange(0, BM)
    gate = tl.full((BM, BN), 0, tl.float32)
    up = tl.full((BM, BN), 0, tl.float32)
    for k in range(tl.cdiv(H, BK)):
        kk = k * BK + ks
        values = tl.load(X + token * H + kk, kk < H, 0)
        a = tl.where(rs[:, None] == 0, values[None, :], 0.0)
        address = expert * H * I + kk[:, None] * I + ns[None, :]
        mask = (kk[:, None] < H) & (ns[None, :] < I)
        g = tl.load(Gate + address, mask, 0)
        u = tl.load(Up + address, mask, 0)
        gate += tl.dot(a.to(X.dtype.element_ty), g, input_precision="ieee")
        up += tl.dot(a.to(X.dtype.element_ty), u, input_precision="ieee")
    gv = gate.to(X.dtype.element_ty).to(tl.float32)
    uv = up.to(X.dtype.element_ty).to(tl.float32)
    value = (gv * tl.sigmoid(gv)) * uv
    tl.store(
        Hidden + (row + rs[:, None]) * I + ns[None, :],
        value,
        (rs[:, None] == 0) & (ns[None, :] < I),
    )


@triton.jit
def _direct_down(
    Hidden,
    Down,
    Ids,
    PackedAssignments,
    Projected,
    I: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PACKED: tl.constexpr,
    COLUMNS_FIRST: tl.constexpr,
):
    if COLUMNS_FIRST:
        row = tl.program_id(1)
        column_tile = tl.program_id(0)
    else:
        row = tl.program_id(0)
        column_tile = tl.program_id(1)
    if PACKED:
        assignment = tl.load(PackedAssignments + row).to(tl.int32)
    else:
        assignment = row
    expert = tl.load(Ids + assignment).to(tl.int32)
    ns = column_tile * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    rs = tl.arange(0, BM)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k in range(tl.cdiv(I, BK)):
        kk = k * BK + ks
        values = tl.load(Hidden + row * I + kk, kk < I, 0)
        a = tl.where(rs[:, None] == 0, values[None, :], 0.0)
        b = tl.load(
            Down + expert * I * H + kk[:, None] * H + ns[None, :],
            (kk[:, None] < I) & (ns[None, :] < H),
            0,
        )
        acc += tl.dot(a.to(Hidden.dtype.element_ty), b, input_precision="ieee")
    tl.store(
        Projected + (row + rs[:, None]) * H + ns[None, :],
        acc,
        (rs[:, None] == 0) & (ns[None, :] < H),
    )


@triton.jit
def _ordered_combine(
    Projected, Weights, Out, H: tl.constexpr, TOP_K: tl.constexpr, BN: tl.constexpr
):
    token = tl.program_id(0)
    ns = tl.program_id(1) * BN + tl.arange(0, BN)
    result = tl.full((BN,), 0, tl.float32)
    for slot in range(TOP_K):
        row = token * TOP_K + slot
        value = tl.load(Projected + row * H + ns, ns < H, 0).to(tl.float32)
        weight = tl.load(Weights + row).to(tl.float32)
        result += value * weight
    tl.store(Out + token * H + ns, result, ns < H)


def safe_capacity(tokens, top_k, experts, bm):
    a = tokens * top_k
    return min(a, triton.cdiv(a, bm) + experts - 1, experts * triton.cdiv(tokens, bm))


def _grid(a, n, tile):
    columns = triton.cdiv(n, tile["n"])
    return (columns, a) if tile["columns_first"] else (a, columns)


def _noop():
    return None


class DirectPlan:
    def compute(self):
        self.gate()
        self.down()
        self.combine()
        return self.out

    def run(self):
        self.metadata()
        return self.compute()

    def guards_ok(self):
        return all(bool(t[[0, -1]].isnan().all()) for t in self._guards)


def prepare(x, weights, route, cfg, variant="D5", *, tuning=None, guards=False, buffers=None):
    """Bind static storage. Each invocation reads the current contents of the routing tensors."""
    if variant not in ("D0", "D1", "D2", "D3", "D4", "D5"):
        raise ValueError(variant)
    t, h = x.shape
    e, i, _ = weights.down.shape
    k = route.top_k
    if (
        (e, k) != (64, 8)
        or route.num_tokens != t
        or x.dtype != torch.bfloat16
        or x.device.type != "cuda"
    ):
        raise ValueError("Requires BF16 CUDA OLMoE activations and 64 experts with top-8 routing")
    if t < 1 or (variant == "D2" and t != 1):
        raise ValueError("Requires positive T; the D2 packed lookup control requires T=1")
    if any(not z.is_contiguous() for z in (x, *weights.tensors(), route.expert_ids, route.weights)):
        raise ValueError("Requires contiguous tensors")
    if variant != "D5" and tuning:
        raise ValueError("Only D5 accepts independent stage choices")
    a = t * k
    plan = DirectPlan()
    plan._guards = []

    def output(rows, cols):
        if not guards:
            return x.new_empty(rows, cols)
        storage = x.new_full((rows + 2, cols), float("nan"))
        plan._guards.append(storage)
        return storage[1:-1]

    if buffers is None:
        plan.hidden, plan.proj, plan.out = output(a, i), output(a, h), output(t, h)
    else:
        if guards:
            raise ValueError("Guarded validation allocates its own buffers")
        plan.hidden, plan.proj, plan.out = buffers
    workspace = [plan.hidden, plan.proj, plan.out]
    plan.metadata = _noop
    ids = route.expert_ids
    assignment = inverse = counts = ids  # Unused pointers disappear in constexpr specializations.
    if variant in ("D0", "D1", "D2"):
        pack = TorchPack(ids, cfg.block_m)
        assignment, inverse, counts = (
            pack.packed.assignment_ids,
            pack.packed.inverse,
            pack.packed.counts,
        )
        workspace.extend(
            [
                assignment,
                inverse,
                counts,
                pack.packed.offsets,
                pack.ends,
                pack.temp,
                pack.values,
                pack.arange,
                pack.ones,
            ]
        )
        plan.metadata = pack.run
    elif variant == "D3":
        inverse = torch.arange(a, device=x.device, dtype=torch.long)
        workspace.append(inverse)
    opts = {"num_warps": cfg.num_warps}
    m, n, step = cfg.block_m, cfg.block_n, cfg.block_k
    if variant in ("D0", "D1"):
        cap = triton.cdiv(a, m) + e - 1 if variant == "D0" else safe_capacity(t, k, e, m)
        plan.capacity = cap
        plan.gate = partial(
            _gate_up[(cap, triton.cdiv(i, n))],
            x,
            weights.gate,
            weights.up,
            assignment,
            pack.packed.offsets,
            pack.ends,
            plan.hidden,
            h,
            i,
            e,
            k,
            e,
            m,
            n,
            step,
            **opts,
        )
        plan.down = partial(
            _down[(cap, triton.cdiv(h, n))],
            plan.hidden,
            weights.down,
            pack.packed.offsets,
            pack.ends,
            plan.proj,
            h,
            i,
            e,
            e,
            0,
            m,
            n,
            step,
            **opts,
        )
    else:
        tile = {"n": n, "k": step, "columns_first": False, "warps": cfg.num_warps}
        tune = tuning or {}
        g, d = tune.get("gate", tile), tune.get("down", tile)
        packed = variant == "D2"
        plan.capacity = a
        direct_m = 16 if variant == "D5" else m
        plan.gate = partial(
            _direct_gate_up[_grid(a, i, g)],
            x,
            weights.gate,
            weights.up,
            ids,
            assignment,
            plan.hidden,
            h,
            i,
            k,
            direct_m,
            g["n"],
            g["k"],
            packed,
            g["columns_first"],
            num_warps=g["warps"],
        )
        plan.down = partial(
            _direct_down[_grid(a, h, d)],
            plan.hidden,
            weights.down,
            ids,
            assignment,
            plan.proj,
            i,
            h,
            direct_m,
            d["n"],
            d["k"],
            packed,
            d["columns_first"],
            num_warps=d["warps"],
        )
    if variant in ("D4", "D5"):
        cn = (tuning or {}).get("combine_n", cfg.combine_n)
        cw = 4 if variant == "D5" else cfg.num_warps
        plan.combine = partial(
            _ordered_combine[(t, triton.cdiv(h, cn))],
            plan.proj,
            route.weights,
            plan.out,
            h,
            k,
            cn,
            num_warps=cw,
        )
    else:
        plan.combine = partial(
            _combine[(t, triton.cdiv(h, cfg.combine_n))],
            plan.hidden,
            weights.down,
            plan.proj,
            ids,
            route.weights,
            inverse,
            counts,
            plan.out,
            h,
            i,
            k,
            0,
            False,
            cfg.combine_n,
            cfg.combine_k,
            **opts,
        )
    if variant in ("D3", "D4", "D5"):
        plan.run = plan.compute
    plan.workspace_bytes = sum(z.untyped_storage().nbytes() for z in workspace)
    return plan
