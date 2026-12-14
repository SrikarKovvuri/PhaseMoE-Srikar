"""Matched SM89 compilation of upstream int32 alignment before/after PR 72289."""

import argparse
import ctypes as C
import hashlib
import json
import subprocess
from pathlib import Path

PIN = "349acd674cd14ca3e41774ebf9e6b134bb35bd07"
REL = "csrc/moe/moe_align_sum_kernels.cu"
HERE = Path(__file__).resolve().parent


def cuda_function(source, symbol):
    start = source.index(symbol + "(")
    start = source.rindex("template <", 0, start)
    end = source.index("\n}\n", source.index("{", start)) + 3
    return source[start:end]


def build(source, dest):
    dest.mkdir(parents=True, exist_ok=False)
    path = dest / REL
    path.parent.mkdir(parents=True)
    path.write_bytes(subprocess.check_output(["git", "-C", source, "show", PIN + ":" + REL]))
    manifest = {
        "pin": PIN,
        "pr_head": "c1c9972722b45f7a84a682c4f187bc0ad87b678a",
        "compiler": subprocess.check_output(["nvcc", "--version"], text=True),
    }
    for name in ("original", "padded"):
        if name == "padded":
            subprocess.run(["git", "apply", str(HERE / "pr-72289.patch")], cwd=dest, check=True)
        s = path.read_text()
        helper = cuda_function(s, "get_local_expert_id")
        math = cuda_function(s, "_moe_align_block_size_small_batch_expert")
        entry = cuda_function(s, "moe_align_block_size_small_batch_expert_kernel")
        # Specialize only the original two template arguments. Preserve runtime kernel parameters.
        entry = entry[entry.index("__global__") :].replace("scalar_t", "int32_t")
        entry = entry.replace("fill_threads", "256").replace(
            "moe_align_block_size_small_batch_expert_kernel(", "phase_align("
        )
        text = (
            "#include <cuda_runtime.h>\n#include <stdint.h>\n"
            "#define CEILDIV(x,y) (((x)+(y)-1)/(y))\n"
        )
        cu = dest / f"{name}.cu"
        cu.write_text(text + helper + math + 'extern "C" ' + entry)
        cubin = dest / (name + ".cubin")
        cmd = ["nvcc", "-O3", "-std=c++17", "-arch=sm_89", "--cubin", str(cu), "-o", str(cubin)]
        subprocess.run(cmd, check=True)
        manifest[name] = dict(
            command=cmd,
            source_sha=hashlib.sha256(cu.read_bytes()).hexdigest(),
            cubin_sha=hashlib.sha256(cubin.read_bytes()).hexdigest(),
        )
    (dest / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")


def checked(rc):
    if rc:
        raise RuntimeError(f"CUDA driver returned {rc}")


class StrideAlign:
    def __init__(self, directory, padded):
        import torch

        # Establish the PyTorch primary context on this host thread before driver module load.
        torch.empty(1, device="cuda")
        if torch.cuda.get_device_capability() != (8, 9):
            raise ValueError("This local diagnostic cubin targets SM89")
        self.driver = C.CDLL("libcuda.so.1")
        self.module = C.c_void_p()
        self.fn = C.c_void_p()
        cubin = directory / ("padded.cubin" if padded else "original.cubin")
        checked(self.driver.cuModuleLoad(C.byref(self.module), str(cubin).encode()))
        checked(self.driver.cuModuleGetFunction(C.byref(self.fn), self.module, b"phase_align"))
        self.smem = (65 * (65 if padded else 64) + 65) * 4
        value = C.c_int()
        self.resources = {"threads": 320, "dynamic_shared_bytes": self.smem}
        for label, attr in (("static_shared_bytes", 1), ("local_bytes", 3), ("registers", 4)):
            checked(self.driver.cuFuncGetAttribute(C.byref(value), attr, self.fn))
            self.resources[label] = value.value
        checked(
            self.driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                C.byref(value), self.fn, 320, C.c_size_t(self.smem)
            )
        )
        self.resources["max_resident_blocks_per_sm"] = value.value

    def __call__(self, ids, bm, n_experts, expert_map=None):
        import torch

        if (
            n_experts != 64
            or ids.dtype != torch.int32
            or ids.numel() >= 1024
            or expert_map is not None
        ):
            raise ValueError("Out of scope for the int32 small-batch schedule experiment")
        n = ids.numel()
        cap = n + 64 * (bm - 1) if n >= 64 else min(n + 64 * (bm - 1), n * bm)
        rows, owners, count = (ids.new_empty(i) for i in (cap, (cap + bm - 1) // bm, 1))
        vals = [C.c_void_p(i.data_ptr()) for i in (ids, rows, owners, count)]
        vals += [
            C.c_void_p(),
            C.c_int(64),
            C.c_int(bm),
            C.c_size_t(n),
            C.c_int(cap),
            C.c_int(ids.shape[1]),
            C.c_bool(False),
            C.c_void_p(),
        ]
        params = (C.c_void_p * len(vals))(*(C.addressof(i) for i in vals))
        checked(
            self.driver.cuLaunchKernel(
                self.fn,
                1,
                1,
                1,
                320,
                1,
                1,
                self.smem,
                C.c_void_p(torch.cuda.current_stream().cuda_stream),
                params,
                None,
            )
        )
        return rows, owners, count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    build(args.checkout, args.destination)
