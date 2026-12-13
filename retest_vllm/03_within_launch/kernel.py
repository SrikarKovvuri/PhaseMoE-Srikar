"""Generate the one-launch BF16 experiment from the hash-pinned stock vLLM kernel."""

import ast
import difflib
import hashlib
import importlib.util
import sys
import tempfile
from functools import cache, partial
from pathlib import Path

from router_generated_schedule.packed import SOURCE_PATH, SOURCE_SHA256

SHORT_TILE = """
@triton.jit
def _one_row(a, b, c, weights, row, expert, col_tile, N, K,
             stride_am, stride_ak, stride_be, stride_bk, stride_bn,
             stride_cm, stride_cn, TOP: tl.constexpr, WEIGHT: tl.constexpr,
             BN: tl.constexpr, BK: tl.constexpr):
    cols = col_tile * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    accum = tl.full((BN,), 0, tl.float32)
    for i in range(0, tl.cdiv(K, BK)):
        k = i * BK + ks
        xv = tl.load(a + (row // TOP) * stride_am + k * stride_ak, k < K, 0)
        wv = tl.load(b + expert * stride_be + cols[:, None] * stride_bn
                    + k[None, :] * stride_bk, (cols[:, None] < N) & (k[None, :] < K), 0)
        accum += tl.sum(wv.to(tl.float32) * xv[None, :].to(tl.float32), 1)
    if WEIGHT:
        accum *= tl.load(weights + row)
    tl.store(c + row * stride_cm + cols * stride_cn, accum.to(tl.bfloat16), cols < N)
"""


def body(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            lines = source.splitlines(keepends=True)
            start = min([node.lineno] + [dec.lineno for dec in node.decorator_list]) - 1
            return "".join(lines[start : node.end_lineno]), node
    raise ValueError(name)


def private_module(code, native):
    cache = tempfile.TemporaryDirectory(prefix="phasemoe-tile-")
    name = "_phasemoe_tile_" + hashlib.sha256(code.encode()).hexdigest()[:20]
    if name in sys.modules:
        cache.cleanup()
        return sys.modules[name]
    path = Path(cache.name) / (name + ".py")
    path.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__.update({k: v for k, v in vars(native).items() if not k.startswith("__")})
    sys.modules[name] = mod
    mod.cache_directory = cache
    spec.loader.exec_module(mod)
    return mod


@cache
def sources(path, schedule):
    """Keep the upstream invoke ABI and dense tensor-core routine verbatim."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unrecognized vLLM source")
    text = data.decode("utf-8")
    kernel, node = body(text, "fused_moe_kernel")
    invoke, _ = body(text, "invoke_fused_moe_triton_kernel")
    # At this pin both entry points receive native expert-sorted IDs. The enclosing
    # kernel verifies a live, local tile before calling the unmodified BF16 math.
    head, _ = kernel.split('    """Implements', 1)
    args = [n.arg for n in node.args.args]
    tile_head = head.replace("def fused_moe_kernel(", "def _native_tile(\n    pid_m, pid_n,")
    tile = kernel[kernel.index("    offs = tl.arange(") :]
    guard = tile.index("    num_tokens_post_padded =")
    tile = tile[:guard] + tile[tile.index("    if not naive_block_assignment:", guard) :]
    s, e = tile.index("    if off_experts == -1:"), tile.index("    offs_bn =")
    tile = tile[:s] + tile[e:]
    kernel_head = head.replace(
        "    USE_TD: tl.constexpr",
        """    MODE: tl.constexpr,
    WORKERS: tl.constexpr,
    ORDER: tl.constexpr,
    USE_TD: tl.constexpr""",
    )
    mapping = kernel[
        kernel.index("    num_pid_in_group =") : kernel.index(
            "    # ----------------------------------------------------------",
            kernel.index("    pid_n ="),
        )
    ].strip("\n")
    full = "_native_tile(pid_m, pid_n, " + ", ".join(args) + ")"
    check = """    tl.static_assert(not naive_block_assignment and not HAS_BIAS and not C_IS_SORTED)
    tl.static_assert(not USE_TD and not USE_TMA_A and not USE_TMA_B)
    tl.static_assert(not use_fp8_w8a8 and not use_int8_w8a8 and not use_int8_w8a16)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    live_rows = tl.load(num_tokens_post_padded_ptr)
"""
    if schedule == "tail":
        route = """    if pid_m * BLOCK_SIZE_M >= live_rows:
        return
    if MODE == 0:
        FULL
    else:
        # Native alignment writes a suffix of padding within each expert tile.
        # The second lane is padding iff there is only one live row.
        base = pid_m * BLOCK_SIZE_M
        second = tl.load(sorted_token_ids_ptr + base + 1)
        if second >= num_valid_tokens:
            if MODE == 1:
                # Opaque identity prevents eliminating the runtime branch when both
                # branches execute identical dense tile math. No memory traffic.
                pid_n = tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [pid_n],
                                                  dtype=tl.int32, is_pure=False, pack=1)
                FULL
            else:
                row = tl.load(sorted_token_ids_ptr + base).to(tl.int64)
                expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
                _one_row(a_ptr, b_ptr, c_ptr, topk_weights_ptr, row, expert, pid_n, N, K,
                         stride_am, stride_ak, stride_be, stride_bk, stride_bn,
                         stride_cm, stride_cn, top_k, MUL_ROUTED_WEIGHT,
                         BLOCK_SIZE_N, BLOCK_SIZE_K)
        else:
            FULL
"""
        main = check + "    pid = tl.program_id(0)\n" + mapping + "\n" + route.replace("FULL", full)
    elif schedule == "persistent":
        from importlib import import_module

        main = import_module("retest_vllm.04_persistent.order").worker_source(check, full)
    else:
        raise ValueError(schedule)
    new_kernel = tile_head + tile + "\n" + SHORT_TILE + "\n" + kernel_head + main
    invoke_header = invoke.replace(
        "    C_is_sorted: bool = False,\n):",
        "    C_is_sorted: bool = False,\n    *, retest_mode=0, retest_workers=0, "
        "retest_order=0, retest_row_bound=None,\n):",
    )
    assert invoke_header != invoke
    new_invoke = (
        invoke_header.replace(
            "    HAS_BIAS = B_bias is not None",
            """    if sorted_token_ids is None or (A.dtype, B.dtype) != (torch.bfloat16,) * 2:
        raise ValueError("Retest implements local BF16 grouped assignments only")
    if retest_row_bound is not None:
        EM = min(EM, retest_row_bound * config["BLOCK_SIZE_M"])
    if retest_workers:
        grid = (retest_workers,)
    HAS_BIAS = B_bias is not None""",
        )
        .replace("    fused_moe_kernel[grid](", "    binary = fused_moe_kernel[grid](")
        .replace(
            "        SWAP_AB=SWAP_AB,",
            """        MODE=retest_mode,
        WORKERS=retest_workers,
        ORDER=retest_order,
        SWAP_AB=SWAP_AB,""",
        )
        + "    return binary\n"
    )
    altered = text.replace(kernel, new_kernel).replace(invoke, new_invoke)
    patch = "".join(
        difflib.unified_diff(
            text.splitlines(True),
            altered.splitlines(True),
            fromfile="a/" + SOURCE_PATH,
            tofile="b/" + SOURCE_PATH,
        )
    )
    return text.splitlines()[0] + "\n" + new_kernel + "\n" + new_invoke, patch


def native_binary_probe(op):
    """Expose Triton's compiled object without changing the original device function."""
    data = Path(op.__file__).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unrecognized vLLM source")
    text, _ = body(data.decode("utf8"), "invoke_fused_moe_triton_kernel")
    text = text.replace("    fused_moe_kernel[grid](", "    binary = fused_moe_kernel[grid](")
    return private_module(text + "    return binary\n", op).invoke_fused_moe_triton_kernel


class Variant:
    """Isolate FC1/FC2 switches in one host thread, with unchanged public allocation policy."""

    def __init__(self, op, schedule, mode=0, stages=(1, 2), workers=0, order=0, bound=None):
        source, self.patch = sources(op.__file__, schedule)
        self.mod = private_module(source, op)
        self.native = op.invoke_fused_moe_triton_kernel
        self.stages = stages
        self.invoke = partial(
            self.mod.invoke_fused_moe_triton_kernel,
            retest_mode=mode,
            retest_workers=workers,
            retest_order=order,
            retest_row_bound=bound,
        )

    def __call__(self, *args, **kwargs):
        # Public dispatch passes top_k positionally; isolated stage probes use kwargs.
        stage = 2 if (args[10] if len(args) > 10 else kwargs["top_k"]) == 1 else 1
        if stage not in self.stages:
            return self.native(*args, **kwargs)
        return self.invoke(*args, **kwargs)
