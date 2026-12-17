"""Isolated vLLM BF16 kernels and PhaseMoE readers. No serving engine."""

import ast
import ctypes as ct
import hashlib
import os
import subprocess
import sys
import tempfile
from functools import cache
from importlib import import_module, util
from pathlib import Path

import torch
import triton
import triton.language as tl

from router_generated_schedule.native import SOURCE_SHA
from router_generated_schedule.producers import _separate

VLLM = "349acd674cd14ca3e41774ebf9e6b134bb35bd07"
SOURCES = {
    "vllm/model_executor/layers/fused_moe/fused_moe.py": SOURCE_SHA,
    "csrc/moe/moe_align_sum_kernels.cu": "25bc4b95922a1f710eda3ff8ee657d0b555dae3f386053c5c47e838d1fa71280",
}
TEMP = tempfile.TemporaryDirectory(prefix="phase-operator-")
TMP = Path(TEMP.name)


def source(i):
    path, sha = list(SOURCES.items())[i]
    p = Path(os.environ["PHASE_VLLM"]) / path
    if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        raise ValueError(f"expected {VLLM} {path} digest {sha}")
    return p


@cache
def native():
    # Preserve upstream device code. Replace stable Torch tensor dispatch by
    # an int32, K8, no expert-map ABI for the same device and caller stream.
    cu = source(1).read_text().splitlines(keepends=True)
    body = (
        "#include <cuda_runtime.h>\n#include <cub/cub.cuh>\n#include <cstdint>\n"
        "#define WARP_SIZE 32\n" + cu[16] + "".join(cu[118:394] + cu[538:552])
    )
    body += """
extern "C" void align_ids(int* ids,int* sorted,int* experts,int* post,int* cs,
                         int e,int bm,int n,int cap,cudaStream_t stream) {
  if (e <= 64 && n < 1024) {
    int t = max(e, 32);
    moe_align_block_size_small_batch_expert_kernel<int,256>
      <<<1,256+t,((t+1)*e+e+1)*4,stream>>>
      (ids,sorted,experts,post,nullptr,e,bm,n,cap,8,false,nullptr);
  } else {
    int p = ((e+31)/32)*32;
    moe_align_block_size_kernel<int><<<2,1024,p*4,stream>>>
      (ids,sorted,experts,post,nullptr,e,p,32,bm,n,cs,cap,8,false);
    count_and_sort_expert_tokens_kernel<int><<<dim3(1,(n+255)/256),256,0,stream>>>
      (ids,sorted,cs,nullptr,n,e,cap,8,false,nullptr);
  }
}
"""
    f = TMP / "native.cu"
    f.write_text(body)
    cuda = Path(os.environ["CUDA_HOME"])
    arch = "".join(map(str, torch.cuda.get_device_capability()))
    lib = TMP / "align.so"
    subprocess.run(
        [
            str(cuda / "bin/nvcc"),
            "-std=c++17",
            "-O3",
            "-arch=sm_" + arch,
            "--shared",
            "-Xcompiler=-fPIC",
            "--cudart=shared",
            "-L" + str(cuda / "lib"),
            str(f),
            "-o",
            str(lib),
        ],
        check=True,
    )
    fn = ct.CDLL(str(lib)).align_ids
    fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 4 + [ct.c_void_p]
    fn.restype = None
    return fn


def align(ids, bm, e, expert_map=None, **kwargs):
    assert expert_map is None and not any(kwargs.values()) and ids.dtype == torch.int32
    assert ids.is_contiguous() and ids.is_cuda and ids.shape[1] == 8 and e in (64, 128, 256)
    n = ids.numel()
    cap = min(n * bm, n + e * (bm - 1))
    d = tuple(ids.new_empty(size) for size in (cap, triton.cdiv(cap, bm), 1))
    cs = ids.new_empty(e + 1) if e > 64 else None
    native()(
        ids.data_ptr(),
        *(z.data_ptr() for z in d),
        cs.data_ptr() if cs is not None else None,
        e,
        bm,
        n,
        cap,
        torch.cuda.current_stream().cuda_stream,
    )
    return d


@cache
def ops():
    p = source(0)
    lines = p.read_text().splitlines(keepends=True)
    names = {
        "write_zeros_to_output",
        "fused_moe_kernel",
        "invoke_fused_moe_triton_kernel",
        "_prepare_expert_assignment",
    }
    parts = [
        "# SPDX-License-Identifier: Apache-2.0\nfrom typing import Any\n"
        "import torch, triton, triton.language as tl\n"
    ]
    for node in ast.parse("".join(lines)).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            parts += lines[start - 1 : node.end_lineno] + ["\n"]
            names.remove(node.name)
    assert not names
    f = TMP / "sparse.py"
    f.write_text("".join(parts))
    spec = util.spec_from_file_location("_pinned_moe", f)
    mod = util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.resolve_moe_use_td = lambda: False
    mod.warn_if_moe_use_td_ineffective = lambda *args, **kwargs: None
    from types import SimpleNamespace

    mod.current_platform = SimpleNamespace(is_integrated_gpu=lambda idx: False)
    mod.moe_align_block_size = align
    # build_owner verifies the pristine full file, then re-reads its two functions.
    mod.__file__ = str(p)
    return mod


@cache
def owner(t):
    assert t in (2, 4, 8)
    builder = import_module("retest_vllm.01_direct_grouped.owner").build_owner
    prefix = import_module("implicit_grouping.03_generalized_owner.reader").prefix
    return builder(op=ops(), row_addressing=None if t == 2 else prefix(t))


@cache
def ballot():
    from ballot import PREFIX

    return import_module("retest_vllm.01_direct_grouped.owner").build_owner(
        op=ops(), row_addressing=PREFIX
    )


def builder(ids, bm, e):
    # Same _separate kernel, sizes and producer flags as implicit_grouping.
    n = ids.numel()
    assert len(ids) <= 8 and e in (64, 128, 256) and bm in (16, 32)
    d = tuple(ids.new_empty(s) for s in (n * bm, n, 1))
    _separate[(1,)](
        ids,
        *d,
        ids,
        len(ids),
        bm,
        n * bm,
        triton.next_power_of_2(n * bm),
        n,
        triton.next_power_of_2(n),
        1,
        e,
        num_warps=4,
    )
    return d


def invoke(fn, a, b, c, w, desc, scale, k, cfg):
    fn(a, b, c, None, None, w, *desc, scale, k, cfg, tl.bfloat16, False, False, False, False, False)


if __name__ == "__main__":
    print(native(), ops(), owner(8))
    ids = torch.arange(64, device="cuda", dtype=torch.int32).view(8, 8)
    for e in (64, 128, 256):
        for d in (align(ids, 16, e), builder(ids, 16, e)):
            print(e, d[0][:16], d[2])
