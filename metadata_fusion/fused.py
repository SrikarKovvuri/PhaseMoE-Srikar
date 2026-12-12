"""Stable OLMoE routing metadata. All launch dimensions depend only on tensor shapes."""

import ctypes
import json
from functools import lru_cache, partial
from pathlib import Path

import torch
import triton
import triton.language as tl
from phasemoe.routing import PackedRouting


@triton.jit
def _histogram(expert, padding):
    # Keep histogram inputs in range. Sorting still uses 64 as its trailing sentinel.
    h = tl.histogram(tl.where(expert < 64, expert, 0), 64)
    return h - tl.where(tl.arange(0, 64) == 0, padding, 0)


@triton.jit
def _write_bounds(counts, Counts, Offsets, Ends, A: tl.constexpr, BM: tl.constexpr):
    es = tl.arange(0, 64)
    base = tl.cumsum(counts, axis=0) - counts
    tl.store(Counts + es, counts)
    tl.store(Offsets + es, base)
    tl.store(Offsets + 64, A)
    tl.store(Ends + es, tl.cumsum((counts + BM - 1) // BM, axis=0))
    return base


@triton.jit
def _block(Ids, Order, Inv, Counts, Offsets, Ends, A: tl.constexpr, BM: tl.constexpr, B: tl.constexpr):
    i = tl.arange(0, B)
    expert = tl.load(Ids + i, i < A, other=64).to(tl.int32)
    counts = _histogram(expert, B - A)
    _write_bounds(counts, Counts, Offsets, Ends, A, BM)
    key = tl.sort(expert * B + i, descending=False)
    slot = key % B
    tl.store(Order + i, slot, i < A)
    tl.store(Inv + slot, i, i < A)


@triton.jit
def _chunk(Ids, Hist, Rank, A: tl.constexpr, B: tl.constexpr, STORE_RANK: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.arange(0, B)
    slot = pid * B + i
    expert = tl.load(Ids + slot, slot < A, other=64).to(tl.int32)
    h = _histogram(expert, tl.maximum(0, (pid + 1) * B - A))
    tl.store(Hist + pid * 64 + tl.arange(0, 64), h)
    if STORE_RANK:
        start = tl.cumsum(h, 0) - h
        key = tl.sort(expert * B + i, descending=False)
        local = i - tl.gather(start, tl.minimum(key // B, 63), 0)
        tl.store(Rank + pid * B + key % B, local, slot < A)


@triton.jit
def _prefix(Hist, Base, Counts, Offsets, Ends, A: tl.constexpr, BM: tl.constexpr, N: tl.constexpr, P: tl.constexpr):
    chunk = tl.arange(0, P)
    e = tl.arange(0, 64)
    ix = chunk[:, None] * 64 + e[None, :]
    h = tl.load(Hist + ix, chunk[:, None] < N, other=0)
    counts = tl.sum(h, 0)
    start = _write_bounds(counts, Counts, Offsets, Ends, A, BM)
    tl.store(Base + ix, tl.cumsum(h, 0) - h + start[None, :], chunk[:, None] < N)


@triton.jit
def _scatter(Ids, Base, Rank, Order, Inv, A: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    expert = tl.load(Ids + i, i < A, other=0).to(tl.int32)
    dest = tl.load(Base + pid * 64 + expert) + tl.load(Rank + i, i < A, other=0)
    tl.store(Order + dest, i, i < A)
    tl.store(Inv + i, dest, i < A)


@triton.jit
def _finish(Ids, Hist, Order, Inv, Counts, Offsets, Ends, A: tl.constexpr, BM: tl.constexpr,
            N: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    chunks = tl.arange(0, P)
    es = tl.arange(0, 64)
    hist = tl.load(Hist + chunks[:, None] * 64 + es[None, :], chunks[:, None] < N, other=0)
    counts = tl.sum(hist, 0)
    starts = tl.cumsum(counts, 0) - counts
    if pid == 0:
        _write_bounds(counts, Counts, Offsets, Ends, A, BM)
    before = tl.sum(tl.where(chunks[:, None] < pid, hist, 0), 0)
    local_h = tl.load(Hist + pid * 64 + es)
    shift = starts + before - (tl.cumsum(local_h, 0) - local_h)
    i = tl.arange(0, B)
    slot = pid * B + i
    expert = tl.load(Ids + slot, slot < A, other=64).to(tl.int32)
    key = tl.sort(expert * B + i, descending=False)
    dest = i + tl.gather(shift, tl.minimum(key // B, 63), 0)
    original = pid * B + key % B
    tl.store(Order + dest, original, slot < A)
    tl.store(Inv + original, dest, slot < A)


@lru_cache
def _native_kernel(device, threads, is_long):
    from torch.cuda._utils import _get_nvrtc_library

    # Some WSL installs only expose the wheel's NVRTC SONAME after an explicit load.
    try:
        _get_nvrtc_library()
    except OSError:
        from importlib.metadata import distribution

        lib = distribution("nvidia-cuda-nvrtc-cu12").locate_file("nvidia/cuda_nvrtc/lib/libnvrtc.so.12")
        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
    source = Path(__file__).with_name("warp.cu").read_text()
    return torch.cuda._compile_kernel(source, "pack_warp",
                                      header_code=f"#define WARPS {threads // 32}\n#define ID_TYPE "
                                                  + ("long long" if is_long else "int"))


class NativeLaunch:
    def __init__(self, ids, outputs, bm, threads):
        from torch.cuda._utils import _check_cuda, _get_cuda_library

        self.fn = _native_kernel(ids.device.index, threads, ids.dtype == torch.int64)
        self.driver = _get_cuda_library()
        self.launch_kernel = self.driver.cuLaunchKernel
        self.check = _check_cuda
        self.tensors = (ids, *outputs)
        self.values = [ctypes.c_void_p(int(t.data_ptr())) for t in self.tensors]
        self.values.extend((ctypes.c_int(ids.numel()), ctypes.c_int(bm)))
        self.argv = (ctypes.c_void_p * len(self.values))(*(ctypes.addressof(v) for v in self.values))
        self.threads = threads

    def __call__(self):
        stream = torch.cuda.current_stream(self.tensors[0].device)
        status = self.launch_kernel(self.fn.func, 1, 1, 1, self.threads, 1, 1, 0,
                                    ctypes.c_void_p(stream.cuda_stream), self.argv, None)
        self.check(status)

    def resources(self):
        result = {"threads": self.threads, "name": "pack_warp"}
        for name, attr in (("static_shared_bytes", 1), ("local_bytes_per_thread", 3), ("registers_per_thread", 4)):
            value = ctypes.c_int()
            self.check(self.driver.cuFuncGetAttribute(ctypes.byref(value), attr, self.fn.func))
            result[name] = value.value
        return result


class Launcher:
    def __init__(self, mode, calls, scratch, storage):
        self.mode = mode
        self.calls = tuple(calls)
        self.scratch = tuple(scratch)
        self.storage = storage

    def __call__(self):
        for call in self.calls:
            call()

    def describe(self):
        kernels = []
        for call in self.calls:
            if isinstance(call, NativeLaunch):
                kernels.append(call.resources())
            elif self.mode != "empty":
                compiled = call()
                kernels.append({"name": compiled.metadata.name, "threads": 32 * compiled.metadata.num_warps,
                                "registers_per_thread": compiled.n_regs, "reported_spills": compiled.n_spills,
                                "shared_bytes": compiled.metadata.shared})
        return {"mode": self.mode, "launches": len(self.calls), "kernels": kernels,
                "output_bytes": self.storage.numel() * self.storage.element_size(),
                "global_scratch_bytes": sum(t.numel() * t.element_size() for t in self.scratch)}


def candidate_modes(assignments):
    if assignments == 0:
        return ["empty"]
    modes = []
    if assignments <= 4096:
        modes += [f"block{w}" for w in (2, 4, 8, 16)]
    if assignments <= 512:
        modes += [f"warp{threads}" for threads in (32, 64, 128, 256, 512) if threads >= assignments]
    modes += [f"two{b}" for b in (128, 256)] + [f"three{b}" for b in (128, 256)]
    return modes


@lru_cache
def _choices():
    with Path(__file__).with_name("frozen.json").open() as stream:
        return json.load(stream)["choices"]


def selected_mode(assignments):
    if not assignments:
        return "empty"
    modes = set(candidate_modes(assignments))
    choices = _choices()
    for t in sorted(choices, key=lambda t: abs(int(t) * 8 - assignments)):
        if choices[t] in modes:
            return choices[t]
    return "three256"


def prepare(ids, bm, mode="auto"):
    """Return ((PackedRouting, tile_ends), launch). Call launch on the caller's stream.

    Input is a validated, contiguous int32/int64 CUDA tensor of expert IDs in [0,64).
    Every replay recomputes all five outputs from the current values of IDs.
    """
    if not ids.is_cuda or ids.dtype not in (torch.int64, torch.int32) or not ids.is_contiguous():
        raise ValueError("Contiguous integer CUDA routing IDs required")
    n = ids.numel()
    if n > 16384 or bm <= 0:
        raise ValueError("Experiment supports 0..16384 assignments and positive tile sizes")
    if mode == "auto":
        mode = selected_mode(n)
    if mode not in candidate_modes(n):
        raise ValueError(f"Unsupported T/variant combination: {n} assignments, {mode}")
    storage = torch.empty(2 * n + 193, device=ids.device, dtype=torch.int64)
    order, inv, counts, offsets, ends = storage.split([n, n, 64, 65, 64])
    result = (PackedRouting(order, inv, counts, offsets), ends)
    scratch = []
    out = (order, inv, counts, offsets, ends)
    if mode == "empty":
        calls = [storage.zero_]
    elif mode.startswith("block"):
        b = triton.next_power_of_2(n)
        calls = [partial(_block[(1,)], ids, *out, n, bm, b, num_warps=int(mode[5:]))]
    elif mode.startswith("warp"):
        calls = [NativeLaunch(ids, out, bm, int(mode[4:]))]
    else:
        three = mode.startswith("three")
        b = int(mode[5:] if three else mode[3:])
        chunks = triton.cdiv(n, b)
        p = triton.next_power_of_2(chunks)
        hist = torch.empty(chunks * 64, dtype=torch.int32, device=ids.device)
        scratch.append(hist)
        if three:
            base = torch.empty_like(hist)
            rank = torch.empty(n, dtype=torch.int32, device=ids.device)
            scratch.extend((base, rank))
            calls = [partial(_chunk[(chunks,)], ids, hist, rank, n, b, True, num_warps=4),
                     partial(_prefix[(1,)], hist, base, counts, offsets, ends, n, bm, chunks, p, num_warps=8),
                     partial(_scatter[(chunks,)], ids, base, rank, order, inv, n, b, num_warps=4)]
        else:
            calls = [partial(_chunk[(chunks,)], ids, hist, hist, n, b, False, num_warps=4),
                     partial(_finish[(chunks,)], ids, hist, *out, n, bm, chunks, p, b, num_warps=4)]
    return result, Launcher(mode, calls, scratch, storage)
