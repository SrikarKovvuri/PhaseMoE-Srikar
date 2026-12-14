"""Verify an unmodified pinned upstream wheel, its checked-out source and loaded extensions."""

import argparse
import hashlib
import importlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

PIN = "349acd674cd14ca3e41774ebf9e6b134bb35bd07"
WHEEL_SHA = "bd2e6ab7883510a555e07feaaae86c6d2fb2d7587ed47b84208e655f11776610"
VERSION = "0.35.0rc1.dev914+g349acd674"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def check(source, wheel):
    import torch
    import vllm
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    if sha(wheel) != WHEEL_SHA or md.version("vllm") != VERSION:
        raise RuntimeError("Unexpected binary distribution")
    if run("git", "-C", source, "rev-parse", "HEAD") != PIN:
        raise RuntimeError("Expected unchanged upstream revision")
    installed = Path(md.distribution("vllm").locate_file("")).resolve()
    if Path(vllm.__file__).resolve().parent != installed / "vllm":
        raise RuntimeError("Stock imports are shadowed by another source tree")
    importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")
    importlib.import_module("vllm.model_executor.layers.fused_moe.router.fused_topk_router")
    ids = torch.arange(16, device="cuda", dtype=torch.int32).reshape(2, 8)
    rows, owners, count = moe_align_block_size(ids, 16, 64)
    torch.cuda.synchronize()
    if count.item() != 256 or not torch.equal(owners[:16], ids.flatten()):
        raise RuntimeError("The GPU alignment probe returned unexpected owners")
    if not torch.equal(rows[:256:16], ids.flatten()):
        raise RuntimeError("The GPU alignment probe returned unexpected source rows")

    tracked = {}
    for line in run("git", "-C", source, "ls-tree", "-r", PIN, "vllm").splitlines():
        info, path = line.split("\t")
        tracked[path] = info.split()[2]
    source_files = {}
    for name, module in list(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if not name.startswith("vllm") or not filename:
            continue
        path = Path(filename).resolve()
        if not path.is_relative_to(installed):
            raise RuntimeError(f"Foreign vLLM module {path}")
        rel = str(path.relative_to(installed))
        if rel in tracked and rel.endswith(".py"):
            content = path.read_bytes()
            blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            if blob != tracked[rel]:
                raise RuntimeError(f"Pinned Git tree differs at {rel}")
            source_files[rel] = blob

    loaded = {
        parts[-1]
        for line in Path("/proc/self/maps").read_text().splitlines()
        if (parts := line.split()) and "/vllm/" in parts[-1] and ".so" in parts[-1]
    }
    binaries = {}
    with zipfile.ZipFile(wheel) as archive:
        for filename in sorted(loaded):
            path = Path(filename).resolve()
            rel = str(path.relative_to(installed))
            with archive.open(rel) as file:
                wheel_digest = hashlib.file_digest(file, "sha256").hexdigest()
            if sha(path) != wheel_digest:
                raise RuntimeError(f"Foreign loaded CUDA binary {filename}")
            binaries[rel] = wheel_digest
    if not any("_moe_C" in k for k in binaries) or not any("/_C_" in k for k in binaries):
        raise RuntimeError(f"Expected both upstream CUDA extension libraries, got {binaries}")
    props = torch.cuda.get_device_properties(0)
    deps = [
        "vllm",
        "torch",
        "triton",
        "torchaudio",
        "torchvision",
        "numpy",
        "transformers",
        "flashinfer-python",
        "safetensors",
        "nvidia-cutlass-dsl",
        "nvidia-cudnn-cu13",
    ]
    return {
        "upstream_sha": PIN,
        "wheel": wheel.name,
        "wheel_sha256": WHEEL_SHA,
        "source_sha_verified_loaded_files": source_files,
        "loaded_wheel_binaries": binaries,
        "checkout_status": run("git", "-C", source, "status", "--short", "--branch"),
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": {
            d: md.version(d)
            for d in deps
            if d in {p.metadata["Name"].lower() for p in md.distributions()}
        },
        "torch_compiled_cuda": torch.version.cuda,
        "torch_build": torch.__config__.show(),
        "toolkit": run("nvcc", "--version"),
        "smi": run("nvidia-smi"),
        "compute_capability": [props.major, props.minor],
        "name": props.name,
        "sm_count": props.multi_processor_count,
        "memory_free_total": torch.cuda.mem_get_info(),
        "relevant_env": {
            k: os.environ[k]
            for k in (
                "CUDA_HOME",
                "CUDA_VISIBLE_DEVICES",
                "CUDA_MODULE_LOADING",
                "TORCH_CUDA_ARCH_LIST",
                "NCCL_P2P_DISABLE",
                "VLLM_USE_TRITON_FLASH_ATTN",
            )
            if k in os.environ
        },
        "probe": {"shape": [2, 8], "grouped_rows": count.item(), "owners_checked": 16},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = check(a.checkout, a.wheel)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        f"Verified {len(result['source_sha_verified_loaded_files'])} Python modules, "
        f"{len(result['loaded_wheel_binaries'])} CUDA binaries and a native GPU alignment."
    )
