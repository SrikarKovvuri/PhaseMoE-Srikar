"""Two-token owner projection. Only native Triton's row-address prefix changes."""

import ast
import difflib
import hashlib
import importlib.util
import sys
import tempfile
from pathlib import Path

from router_generated_schedule import native


def build_owner(adaptive=False, *, op=None, row_addressing=None):
    """Reuse this exact reader with an explicitly supplied, source-identical runtime."""
    if op is None:
        op = native._runtime()[0]
    source = Path(op.__file__).read_bytes()
    assert hashlib.sha256(source).hexdigest() == native.SOURCE_SHA
    lines = source.decode().splitlines(keepends=True)
    functions = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}

    def body(name):
        n = functions[name]
        return "".join(
            lines[min([n.lineno] + [d.lineno for d in n.decorator_list]) - 1 : n.end_lineno]
        )

    original = body("fused_moe_kernel")
    start = original.index("    num_tokens_post_padded = tl.load")
    end = original.index("    if off_experts == -1:", start)
    # Each slot in the first token owns any match in the second token. A second-token
    # slot with no match retains its own tile. Multiple slots in one token are unique.
    addressing = """    tl.static_assert(naive_block_assignment)
    tl.static_assert(not C_IS_SORTED)
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    peer_slots = (1 - pid_m // 8) * 8 + tl.arange(0, 8)
    same = tl.load(expert_ids_ptr + peer_slots) == off_experts
    peer = tl.min(tl.where(same, peer_slots, 16), 0)
    if (pid_m >= 8) & (peer < 16):
        return
    offs_token = tl.where(offs == 0, pid_m, tl.where(offs == 1, peer, 16)).to(tl.int64)
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    token_mask = offs_token < 16
"""
    if adaptive:
        addressing = """    tl.static_assert(not naive_block_assignment and not C_IS_SORTED)
    count = tl.load(num_tokens_post_padded_ptr)
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    if count < 0:
        offs_token = tl.where(offs == 0, pid_m, num_valid_tokens)
    else:
        if pid_m * BLOCK_SIZE_M >= count:
            return
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    offs_token = offs_token.to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
"""
    if row_addressing is not None:
        addressing = row_addressing
    kernel = original[:start] + addressing + original[end:]
    wrapper = body("invoke_fused_moe_triton_kernel")
    code = "# SPDX-License-Identifier: Apache-2.0\n" + kernel + "\n\n" + wrapper
    cache = tempfile.TemporaryDirectory(prefix="phasemoe-t2-owner-")
    path = Path(cache.name) / "owner_kernel.py"
    path.write_text(code, encoding="utf-8")
    name = "_phase_owner_" + hashlib.sha256(code.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__.update({k: v for k, v in vars(op).items() if not k.startswith("__")})
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    # Keep the source available to the Triton JIT throughout capture and replay.
    mod.invoke_fused_moe_triton_kernel.source_directory = cache
    mod.invoke_fused_moe_triton_kernel.row_addressing = addressing
    source_path = "vllm/model_executor/layers/fused_moe/fused_moe.py"
    patched = source.decode().replace(original, kernel, 1)
    mod.invoke_fused_moe_triton_kernel.phase_patch = "".join(
        difflib.unified_diff(
            lines,
            patched.splitlines(keepends=True),
            fromfile="a/" + source_path,
            tofile="b/" + source_path,
        )
    ).replace("\n \n", "\n\n")
    return mod.invoke_fused_moe_triton_kernel
