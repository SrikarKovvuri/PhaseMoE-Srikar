"""Pinned public vLLM Triton MoE operator and single-host-thread scheduling hooks."""

import hashlib
import importlib
import importlib.metadata as md
from contextlib import nullcontext
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F

VERSION = "0.35.0"
COMMIT = "4cc0dd4cb95e7cbe783e2532778520cfda95b914"
SOURCE_SHA = "42823bace6b83907529adbe6380ac332862e188a4281565f93b8e6057cdd6d5b"
MOD = "vllm.model_executor.layers.fused_moe"


@cache
def _runtime():
    pkg = importlib.import_module(MOD)
    op = importlib.import_module(MOD + ".fused_moe")
    digest = hashlib.sha256(Path(op.__file__).read_bytes()).hexdigest()
    if md.version("vllm") != VERSION or digest != SOURCE_SHA:
        raise RuntimeError(f"Expected unchanged vLLM {VERSION} at {COMMIT}, found {digest}")
    topk = importlib.import_module(MOD + ".router.fused_topk_router").fused_topk
    return op, pkg.override_config, topk


def project(x, router):
    return F.linear(x, router)


def select(x, logits):
    return _runtime()[2](x, logits, 8, False)[:2]


def get_config(t):
    op = _runtime()[0]
    return dict(op.try_get_optimal_moe_config((64, 2048, 2048), (64, 2048, 1024), 8, None, t))


def mode_for(t, cfg=None):
    """Native 64-expert, top-8, resident BF16 policy on this discrete GPU."""
    return "direct" if t * 8 * 4 <= 64 else "grouped"


def allocate_assignment(ids, cfg):
    """Match native moe_align_block_size allocations, including its small-M clamp."""
    bm = cfg["BLOCK_SIZE_M"]
    n = ids.numel()
    cap = n + 64 * (bm - 1)
    if n < 64:
        cap = min(n * bm, cap)
    return tuple(ids.new_empty(size, dtype=torch.int32) for size in
                 (cap, (cap + bm - 1) // bm, 1))


def prepare_assignment(ids, cfg, *, grouped=False):
    op = _runtime()[0]
    if grouped:
        return op.moe_align_block_size(ids, cfg["BLOCK_SIZE_M"], 64, None)
    return op._prepare_expert_assignment(ids, cfg, len(ids), 8, 64, None)


def experts(x, w1, w2, weights, ids, cfg=None, variant="untouched", assignment=None,
            words=None, invoke=None):
    """Run the same public operator, replacing only its requested per-call boundaries.

    The benchmark invokes each arm serially on one host thread and one CUDA stream.
    Hooked globals are restored after enqueue or graph capture. Replay needs no hooks.
    """
    op, override_config, _ = _runtime()
    config_context = override_config(cfg) if cfg is not None else nullcontext()
    if variant == "untouched":
        with config_context:
            return op.fused_experts(x, w1, w2, weights, ids, global_num_experts=64)
    old_prepare = op._prepare_expert_assignment
    old_invoke = op.invoke_fused_moe_triton_kernel
    if variant == "passthrough":
        def prepare(*args, **kwargs):
            return old_prepare(*args, **kwargs)
    elif variant in ("prepared", "packed"):
        if variant == "packed" and assignment is None and words is not None:
            from .packed import packed_assignment
            assignment = packed_assignment(words)
        if assignment is None or (variant == "packed" and invoke is None):
            raise ValueError("A prepared descriptor and, for packed mode, its reader are required")
        if callable(assignment):
            prepare = assignment
        else:
            def prepare(*args, **kwargs):
                return assignment
    else:
        raise ValueError(variant)
    try:
        op._prepare_expert_assignment = prepare
        if invoke is not None:
            op.invoke_fused_moe_triton_kernel = invoke
        with config_context:
            return op.fused_experts(x, w1, w2, weights, ids, global_num_experts=64)
    finally:
        op._prepare_expert_assignment = old_prepare
        op.invoke_fused_moe_triton_kernel = old_invoke


def bind_experts(x, w1, w2, ids, weights, *, config=None, variant=None,
                 assignment=None, invoke=None):
    if variant is None:
        variant = "packed" if invoke is not None else (
            "prepared" if assignment is not None else "untouched")
    return lambda: experts(x, w1, w2, weights, ids, config, variant, assignment, invoke=invoke)


def provenance():
    op = _runtime()[0]
    return dict(vllm=VERSION, commit=COMMIT, torch=str(torch.__version__),
                cuda=torch.version.cuda, triton=md.version("triton"),
                device=torch.cuda.get_device_name(), source=op.__file__,
                source_sha256=SOURCE_SHA, gate="BF16 linear, bias absent",
                routing="native fused_topk softmax FP32, top-8, renormalize=False",
                expert_entry="vllm.model_executor.layers.fused_moe.fused_moe.fused_experts",
                config_by_live_tokens={str(t): get_config(t) for t in (1, 2, 3, 4, 8)})

