"""Pinned SGLang CUDA alignment backend, no sglang/TVM install.

Apache-2.0. See PRIOR_ART.md. SM89, contiguous int32 valid expert IDs only.
All inputs must be validated on the host before measurement (ids in [0, e)).
This adapter runs the alignment kernel and returns vLLM-compatible descriptors.
Compare with CUDA graph replay. Avoid attributing eager ctypes overhead to SGLang.
"""

import ctypes as C
import functools
from pathlib import Path

import torch

if __package__:
    from .sglang_pair import moe_align_small_numel
else:
    from sglang_pair import moe_align_small_numel

PIN = "76115e58bc1e0309133714fce838d078b4d93f0d"
_ROOT = Path(__file__).resolve().parent


def _capacity(n, bm, e):
    cap = n * bm if n < e + 1 else n + (e + 1) * (bm - 1)
    return (cap + 3) // 4 * 4


def select(n, bm, e):
    """Normal CUDA select_single_cta_threads, warp 32 and 1024 threads."""
    if n <= 0 or e <= 0 or bm <= 0:
        raise ValueError("Empty or invalid dimensions")
    fits = max(n, e + 1) <= 1024
    short = n <= 16 and _capacity(n, bm, e) <= n * 16
    if fits and not (short or n * n <= e + 1):
        return "single_cta"
    if n <= 64:
        return "pairwise"
    raise ValueError("Outside the two pinned single-launch SGLang paths")


def _check(code, where):
    if code:
        raise RuntimeError(f"{where} failed with code {code}")


def compile_cubin(sm=89):
    """CPU-only compilation using PyTorch's installed NVRTC. No CUDA device needed."""
    libs = Path(torch.__file__).resolve().parent.parent / "nvidia" / "cuda_nvrtc" / "lib"
    candidates = sorted(libs.glob("libnvrtc.so.*"))
    nv = C.CDLL(str(candidates[0]) if candidates else "libnvrtc.so."+torch.version.cuda.split(".")[0])
    expr = b"&moe_align_single_cta_kernel<int, false, false, false>"
    src = (_ROOT / "sglang_single.cu").read_bytes()
    program = C.c_void_p()
    _check(nv.nvrtcCreateProgram(C.byref(program), src, b"sglang_single.cu", 0, None, None), "create")
    try:
        _check(nv.nvrtcAddNameExpression(program, expr), "entrypoint")
        opts = (C.c_char_p * 2)(b"--std=c++17", f"--gpu-architecture=sm_{sm}".encode())
        if nv.nvrtcCompileProgram(program, len(opts), opts):
            size = C.c_size_t()
            _check(nv.nvrtcGetProgramLogSize(program, C.byref(size)), "log size")
            log = C.create_string_buffer(size.value)
            _check(nv.nvrtcGetProgramLog(program, log), "log")
            raise RuntimeError(log.value.decode())
        kernel = C.c_char_p()
        _check(nv.nvrtcGetLoweredName(program, expr, C.byref(kernel)), "entry name")
        size = C.c_size_t()
        _check(nv.nvrtcGetCUBINSize(program, C.byref(size)), "cubin size")
        data = C.create_string_buffer(size.value)
        _check(nv.nvrtcGetCUBIN(program, data), "cubin")
        return data.raw, kernel.value
    finally:
        nv.nvrtcDestroyProgram(C.byref(program))


@functools.lru_cache(None)
def _load(device):
    major, minor = torch.cuda.get_device_capability(device)
    cubin, name = compile_cubin(major * 10 + minor)
    cuda = C.CDLL("libcuda.so.1")
    module = C.c_void_p()
    fn = C.c_void_p()
    _check(cuda.cuModuleLoadData(C.byref(module), cubin), "cuModuleLoadData")
    _check(cuda.cuModuleGetFunction(C.byref(fn), module, name), "cuModuleGetFunction")
    return cuda, module, fn


def _launch(ids, e, bm, sorted_ids, experts, count):
    n, cap = ids.numel(), sorted_ids.numel()
    if max(e + 1, n) > 1024:
        raise ValueError("CUDA block cannot cover all assignments and buckets")
    width = min(1024, ((max(n, e + 1, (cap + 31) // 32) + 31) // 32) * 32)
    shared = 4 * (width + (width + 31) // 32)
    device = ids.get_device()
    cuda, module, fn = _load(device)
    args = [C.c_void_p(t.data_ptr()) for t in (ids, sorted_ids, experts, count)]
    args.extend(C.c_int32(x) for x in (n, e + 1, bm))
    args.extend((C.c_uint32(cap), C.c_uint32(experts.numel()), C.c_bool(True), C.c_bool(False)))
    parameters = (C.c_void_p * len(args))(*(C.addressof(x) for x in args))
    stream = C.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    _check(cuda.cuLaunchKernel(fn, 1, 1, 1, width, 1, 1, shared, stream, parameters, None), "cuLaunchKernel")


def prepare(ids, cfg, e, mode="auto"):
    """Run SGLang's CUDA alignment choice or force either path for diagnostics."""
    if not ids.is_cuda or ids.dtype != torch.int32 or not ids.is_contiguous() or ids.ndim != 2:
        raise ValueError("Expected contiguous CUDA int32 top-k IDs")
    if ids.get_device() != torch.cuda.current_device():
        raise ValueError("Run under the IDs' CUDA device context")
    n, bm = ids.numel(), int(cfg["BLOCK_SIZE_M"])
    if min(n, e, bm) <= 0 or n > 1024 or e > 8191 or bm > 1024:
        raise ValueError("Outside the adapter's small-batch contract")
    if mode == "auto":
        mode = select(n, bm, e)
    cap = _capacity(n, bm, e)
    output = tuple(torch.empty((size,), dtype=torch.int32, device=ids.device)
                   for size in (cap, (cap + bm - 1) // bm, 1))
    if mode == "pairwise" and n <= 64:
        moe_align_small_numel(ids, e + 1, bm, *output)
    elif mode == "single_cta":
        _launch(ids, e, bm, *output)
    else:
        raise ValueError(f"Unsupported mode or assignment count: {mode} @ {n}")
    return output


