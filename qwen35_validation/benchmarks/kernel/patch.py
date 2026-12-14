"""Capture-time controls for the pinned BF16 TritonExperts path.

Serving callers must use the ordinary single-rank Qwen FusedTopKRouter, whose
live IDs are distinct within a token. Supplied diagnostic IDs are checked by
Bank before capture. No host reads of changing route data in a captured call.
"""

from contextlib import ExitStack
from contextvars import ContextVar
from functools import cache, wraps
from importlib import import_module
from inspect import signature
from unittest.mock import patch


def supports(action, t, *, serving=False, width=512, eligible_sizes=(8,)):
    if serving and (t not in eligible_sizes or t not in (4, 5, 6, 7, 8) or width != 512):
        return False
    if width not in (512, 1024):
        return False
    if action in ("B", "C"):
        return 1 <= t <= 64
    if action == "D":
        return 1 <= t <= 8
    return action == "E" and t in (2, 4, 8)


@cache
def owner(t):
    """Preserve native zero-fill for *each* -1, even with many padded rows."""
    reader = import_module("implicit_grouping.01_owner_reproduction.owner")
    prefix = reader.reader(t).row_addressing
    if t == 2:
        guarded = prefix.replace(
            "tl.where(same, peer_slots", "tl.where(same & (off_experts >= 0), peer_slots"
        )
    else:
        guarded = prefix.replace(
            "same = tl.load(expert_ids_ptr + slots) == off_experts",
            "same = (tl.load(expert_ids_ptr + slots) == off_experts) & "
            "((off_experts >= 0) | (slots == pid_m))",
        )
    if guarded == prefix:
        raise RuntimeError("Unknown owner prefix")
    return reader.build_owner(op=reader.OPS, row_addressing=guarded)


def install(
    action,
    tile,
    callback=None,
    *,
    serving=True,
    width=512,
    record=None,
    padded=False,
    eligible_sizes=(8,),
):
    """Install once per worker or reversibly for one graph. N observes native dispatch."""
    import torch
    from vllm.model_executor.layers.fused_moe.experts import triton_moe as ops
    from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask

    from implicit_grouping.benchmarks.arms import builder
    from vllm_main_integration.benchmarks.variants import direct

    if action not in ("B", "C", "D", "E", "N"):
        raise ValueError(action)
    if action in ("D", "E") and tile["BLOCK_SIZE_M"] not in (16, 32):
        raise ValueError(tile)

    frame = ContextVar("qwen_experts", default=None)
    original_apply = ops.TritonExperts.apply
    params = signature(original_apply)
    original_config = ops.try_get_optimal_moe_config
    original_prepare = ops._prepare_expert_assignment
    original_invoke = ops.invoke_fused_moe_triton_kernel
    original_sum = ops.TritonExperts.moe_sum

    @wraps(original_apply)
    def apply(self, *args, **kwargs):
        data = params.bind(self, *args, **kwargs).arguments
        x, w1, w2 = data["hidden_states"], data["w1"], data["w2"]
        ids, probs = data["topk_ids"], data["topk_weights"]
        t = len(x)
        eligible = (
            supports(action, t, serving=serving, width=width, eligible_sizes=eligible_sizes)
            and type(self) is ops.TritonExperts
            and x.shape == (t, 2048)
            and w1.shape == (256, width * 2, 2048)
            and w2.shape == (256, 2048, width)
            and ids.shape == probs.shape == (t, 8)
            and x.dtype == w1.dtype == w2.dtype == torch.bfloat16
            and ids.dtype == torch.int32
            and probs.dtype == torch.float32
            and all(a.is_cuda and a.is_contiguous() for a in (x, w1, w2, ids, probs))
            and data["expert_map"] is None
            and data["global_num_experts"] in (256, -1)
            and not data["apply_router_weight_on_input"]
            and self.quant_dtype is None
            and self._lora_context is None
            and not self.defer_finalize
            and not self._uses_post_gemm2_hook(t)
            and not ops._weights_host_resident(w1, w2)
        )
        token = frame.set(dict(eligible=eligible, ids=ids, active=False))
        try:
            return original_apply(self, *args, **kwargs)
        finally:
            frame.reset(token)

    def config(*args, **kwargs):
        state = frame.get()
        if state and state["eligible"]:
            return dict(tile)
        return original_config(*args, **kwargs)

    def prepare(ids, cfg, t, k, e, expert_map, **kwargs):
        state = frame.get()
        active = (
            state is not None
            and state["eligible"]
            and (k, e) == (8, 256)
            and ids is state["ids"]
            and expert_map is None
            and not any(kwargs.values())
        )
        if active and action in ("B", "E"):
            desc = direct(ids, cfg)
        elif active and action == "C":
            desc = ops.moe_align_block_size(ids, cfg["BLOCK_SIZE_M"], e, None)
        elif active and action == "D":
            desc = builder(ids, cfg, e)
        else:
            desc = original_prepare(ids, cfg, t, k, e, expert_map, **kwargs)
        if state is not None:
            state["active"] = active
        path = "direct" if desc[0] is None else "grouped"
        if active:
            path = {"D": "builder", "E": "owner"}.get(action, path)
        reason = "eligible" if active else ("native" if action == "N" else "shape_or_contract")
        if callback:
            callback(t, path, active, reason)
        if record is not None:
            record.update(path=path, active=active, reason=reason, tile=dict(cfg))
        return desc

    def invoke(*args, **kwargs):
        state = frame.get()
        fn = original_invoke
        if state and state["active"] and action == "E":
            fn = owner(len(state["ids"]))
        inspect_fc = record is not None and "fc" in record
        if inspect_fc:
            args[2].fill_(float("nan"))
        result = fn(*args, **kwargs)
        if inspect_fc:
            record["fc"].append(args[2].clone())
        return result

    def reduce(self, input, output, topk_ids=None, expert_map=None):
        state = frame.get()
        # Standalone grouping drops masked rows. Use the existing pad-aware
        # reducer during padded captures, including its full cost in serving.
        if (
            state
            and state["active"]
            and action in ("C", "D")
            and (padded or get_moe_padding_mask(len(output)) is not None)
        ):
            return ops.ops.moe_sum(input, output, state["ids"], None)
        return original_sum(self, input, output, topk_ids, expert_map)

    with ExitStack() as stack:
        stack.enter_context(patch.object(ops.TritonExperts, "apply", apply))
        stack.enter_context(patch.object(ops.TritonExperts, "moe_sum", reduce))
        stack.enter_context(patch.object(ops, "try_get_optimal_moe_config", config))
        stack.enter_context(patch.object(ops, "_prepare_expert_assignment", prepare))
        stack.enter_context(patch.object(ops, "invoke_fused_moe_triton_kernel", invoke))
        return stack.pop_all()
