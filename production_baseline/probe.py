"""Probe public imports and native operator schemas without launching GPU work."""

import argparse
import hashlib
import importlib
import importlib.metadata as dist
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from vllm_backend import SOURCE, load_published


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    facts = {
        "python": sys.version,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cuda_tool_paths": {
            name: shutil.which(name)
            for name in ("nvcc", "compute-sanitizer", "nsys", "ncu", "nvidia-smi")
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    sys.path.insert(0, str(a.wheel))
    facts["packages"] = {}
    for name in ("vllm", "sglang", "sgl-kernel", "flashinfer-python", "triton", "transformers"):
        try:
            facts["packages"][name] = dist.version(name)
        except dist.PackageNotFoundError:
            facts["packages"][name] = None
    facts["api_import"] = {}
    for name in (
        "vllm.model_executor.layers.fused_moe.fused_moe",
        "sglang.srt.layers.moe.fused_moe_triton.layer",
    ):
        try:
            importlib.import_module(name)
            facts["api_import"][name] = "imported"
        except Exception as exc:
            facts["api_import"][name] = repr(exc)
    module = load_published(a.wheel)
    facts["published_configs"] = {
        t: module.get_default_config(t, 64, 1024, 2048, 8, None) for t in (1, 128)
    }
    facts["native_operators"] = [
        str(op.default._schema)
        for op in (
            torch.ops._C.silu_and_mul,
            torch.ops._moe_C.moe_align_block_size,
            torch.ops._moe_C.moe_sum,
        )
    ]
    facts["upstream_sources"] = {}
    for path in [
        a.wheel / "vllm" / SOURCE,
        a.wheel / "sglang/srt/layers/moe/fused_moe_triton/fused_moe_triton_kernels.py",
    ]:
        facts["upstream_sources"][str(path.relative_to(a.wheel))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    # One assignment suffices to distinguish weighting before versus after BF16 storage.
    z, w = torch.tensor(1.004), torch.tensor(0.3)
    facts["rounding_example"] = {
        "fp32_down": float(z),
        "fp32_route_weight": float(w),
        "weight_then_round": float((z * w).bfloat16()),
        "round_then_weight_then_final_round": float((z.bfloat16().float() * w).bfloat16()),
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(facts, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
