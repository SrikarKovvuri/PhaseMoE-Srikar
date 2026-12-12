"""Execute the BF16 experts from the official vLLM 0.11.2 wheel with fixed workspaces."""

import ast
import hashlib
import importlib.util
import json
import sys
import tempfile
from functools import partial
from pathlib import Path

import torch
import triton
import triton.language as tl

SOURCE = "model_executor/layers/fused_moe/fused_moe.py"
SHA256 = "fc914838b21bee49cb91322840aeeabc5334975f7d2d3aadc7c92f133193b829"


def load_published(wheel):
    """Import exact functions without pulling server and quantization dependencies into Torch."""
    package = Path(wheel) / "vllm"
    source = package / SOURCE
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"Expected vLLM 0.11.2 wheel source {SHA256}, got {digest}")
    for lib in ("_C.abi3.so", "_moe_C.abi3.so"):
        torch.ops.load_library(str(package / lib))
    lines = source.read_text().splitlines(keepends=True)
    names = {
        "fused_moe_kernel",
        "write_zeros_to_output",
        "invoke_fused_moe_kernel",
        "get_default_config",
    }
    # Triton JIT reads a physical source file. Preserve full decorator/function text.
    code = [line for line in lines[:8] if line.startswith("# SPDX-")]
    code += [
        "from typing import Any\nimport torch, triton, triton.language as tl\n",
        "def vllm_is_batch_invariant(): return False\n",
    ]
    for node in ast.parse("".join(lines)).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            start = min([node.lineno] + [dec.lineno for dec in node.decorator_list])
            code.extend(lines[start - 1 : node.end_lineno])
            code.append("\n")
            names.remove(node.name)
    if names:
        raise ValueError(names)
    cache = tempfile.TemporaryDirectory(prefix="phasemoe-vllm-")
    module_path = Path(cache.name) / "published.py"
    module_path.write_text("".join(code))
    spec = importlib.util.spec_from_file_location("phasemoe_published_vllm", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.cache_dir = cache
    module.config_dir = source.parent / "configs"
    return module


@triton.jit
def _staged_swiglu(gate_up, out, width: tl.constexpr, N: tl.constexpr):
    a = tl.program_id(0)
    k = tl.program_id(1) * N + tl.arange(0, N)
    g = tl.load(gate_up + a * (2 * width) + k).to(tl.float32)
    u = tl.load(gate_up + a * (2 * width) + width + k).to(tl.float32)
    tl.store(out + a * width + k, g * tl.sigmoid(g) * u)


@triton.jit
def _slot_combine(z, weights, out, H: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    t = tl.program_id(0)
    n = tl.program_id(1) * N + tl.arange(0, N)
    total = tl.full((N,), 0, tl.float32)
    for s in tl.static_range(K):
        a = t * K + s
        total += tl.load(z + a * H + n).to(tl.float32) * tl.load(weights + a)
    tl.store(out + t * H + n, total)


def format_weights(w):
    return (
        torch.cat([w.gate.transpose(1, 2), w.up.transpose(1, 2)], dim=1).contiguous(),
        w.down.transpose(1, 2).contiguous(),
    )


class PublishedExperts:
    def __init__(self, module, x, packed_weights, routing, *, staged, config=None):
        self.x, self.routing, self.staged = x, routing, staged
        self.w1, self.w2 = packed_weights
        t, self.h = x.shape
        a = routing.expert_ids.numel()
        self.i = self.w2.shape[2]
        device_name = torch.cuda.get_device_name().replace(" ", "_")
        config_file = module.config_dir / f"E=64,N={self.i},device_name={device_name}.json"
        if config is not None:
            self.config, self.config_origin = config, "training candidate"
        elif config_file.exists():
            configs = json.loads(config_file.read_text())
            configs.pop("triton_version", None)
            self.config = configs[min(configs, key=lambda n: abs(int(n) - t))]
            self.config_origin = config_file.name
        else:
            self.config = module.get_default_config(t, 64, self.i, self.h, 8, None)
            self.config_origin = "published default; " + config_file.name + " absent"
        self.bm = self.config["BLOCK_SIZE_M"]
        self.ids = torch.empty_like(routing.expert_ids, dtype=torch.int32)

        def intbuf(size):
            return torch.empty(size, device=x.device, dtype=torch.int32)

        self.sorted_ids = intbuf(a + 64 * (self.bm - 1))
        self.experts = intbuf(triton.cdiv(self.sorted_ids.numel(), self.bm))
        self.padded = intbuf(1)
        pool = x.new_empty(a * max(self.h, 2 * self.i))
        self.gate_up = pool[: a * 2 * self.i].view(t, 8, 2 * self.i)
        self.z = pool[: a * self.h].view(t, 8, self.h)
        self.hidden = x.new_empty(a, self.i)
        self.out = torch.empty_like(x)
        invoke = partial(
            module.invoke_fused_moe_kernel,
            A_scale=None,
            B_scale=None,
            B_zp=None,
            topk_weights=routing.weights,
            sorted_token_ids=self.sorted_ids,
            expert_ids=self.experts,
            num_tokens_post_padded=self.padded,
            config=self.config,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )
        self.gate = partial(invoke, x, self.w1, self.gate_up, mul_routed_weight=False, top_k=8)
        self.down = partial(
            invoke, self.hidden, self.w2, self.z, mul_routed_weight=not staged, top_k=1
        )

    def run(self):
        self.ids.copy_(self.routing.expert_ids)
        torch.ops._moe_C.moe_align_block_size(
            self.ids, 64, self.bm, self.sorted_ids, self.experts, self.padded
        )
        self.gate()
        if self.staged:
            _staged_swiglu[(self.hidden.shape[0], self.i // 128)](
                self.gate_up, self.hidden, self.i, 128
            )
        else:
            torch.ops._C.silu_and_mul(self.hidden, self.gate_up.view(-1, self.i * 2))
        self.down()
        if self.staged:
            _slot_combine[(self.x.shape[0], self.h // 128)](
                self.z, self.routing.weights, self.out, self.h, 8, 128
            )
        else:
            torch.ops._moe_C.moe_sum(self.z, self.out)
        return self.out
