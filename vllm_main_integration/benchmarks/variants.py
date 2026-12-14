"""Experimental switches in the pinned vLLM model factory. All switches are host-side setup."""

import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path

import torch
from vllm.model_executor.layers.fused_moe.fused_globalize_align_block_size import (
    fused_globalize_align_block_size,
)

from router_generated_schedule.native import allocate_assignment
from router_generated_schedule.producers import produce, write_schedule

EXPERTS = importlib.import_module("vllm.model_executor.layers.fused_moe.experts.triton_moe")
OPS = importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")
NATIVE_PREP = EXPERTS._prepare_expert_assignment
NATIVE_INVOKE = EXPERTS.invoke_fused_moe_triton_kernel
PREP_SMALL = {"B", "C", "C_parallel", "D", "D_parallel"}
CUSTOM = {"C", "C_parallel", "D", "D_parallel", "custom_native", "custom_direct"}


@cache
def patched_align():
    """Import the exact branch patch under an alias in the stock process for interleaving."""
    root = Path(tempfile.mkdtemp(prefix="phasemoe-patched-module-"))
    rel = Path("vllm/model_executor/layers/fused_moe")
    (root / rel).mkdir(parents=True)
    pristine = importlib.import_module("vllm.model_executor.layers.fused_moe.moe_align_block_size")
    shutil.copy(pristine.__file__, root / rel / "moe_align_block_size.py")
    patch = Path(__file__).resolve().parents[1] / "patches/small-align.patch"
    subprocess.run(["git", "apply", str(patch)], cwd=root, check=True)
    for name, file in [
        ("vllm.model_executor.layers.fused_moe.small_align", "small_align.py"),
        ("_phasemoe_pinned_align", "moe_align_block_size.py"),
    ]:
        spec = importlib.util.spec_from_file_location(name, root / rel / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module.moe_align_block_size


def standalone(ids, cfg):
    schedule = allocate_assignment(ids, cfg)
    write_schedule(ids, *schedule, bm=cfg["BLOCK_SIZE_M"])
    return schedule


def grouped(ids, cfg):
    return OPS.moe_align_block_size(ids, cfg["BLOCK_SIZE_M"], 64, None)


def direct(ids, cfg):
    return (None, ids.view(-1), ids.new_full((1,), ids.numel() * cfg["BLOCK_SIZE_M"]))


def custom_routes(x, gate, cfg, tag, diagnostic=False):
    p = x.new_empty((len(x), 8), dtype=torch.float32)
    ids = x.new_empty((len(x), 8), dtype=torch.int32)
    integrated = tag.startswith("D")
    parallel = tag.endswith("parallel")
    logits = x.new_empty((len(x), 64)) if parallel or diagnostic else x
    schedule = allocate_assignment(ids, cfg) if integrated else None
    produce(
        "D" if integrated else "C",
        x,
        gate,
        logits,
        p,
        ids,
        *(schedule or ()),
        bm=cfg["BLOCK_SIZE_M"],
        parallel=parallel,
        diagnostic=diagnostic,
    )
    return logits, p, ids, schedule


def replace(stack, obj, name, value):
    """Restore original descriptors after capture, including methods inherited from the class."""
    local = name in vars(obj)
    prior = getattr(obj, name)
    setattr(obj, name, value)
    if local:
        stack.callback(setattr, obj, name, prior)
    else:
        stack.callback(delattr, obj, name)


class Arm:
    def __init__(self, model, x, tag, cfg, *, reuse=None, adaptive=None):
        self.model, self.x, self.tag, self.cfg = model, x, tag, cfg
        self.reuse, self.adaptive = reuse, adaptive
        self.gate = model.runner.gate
        self.router = model.runner.router
        self.forward = model.bind(x)
        self.receive_count = x.new_full((1,), len(x), dtype=torch.int32) if tag == "F" else None
        self.frozen = None
        self.emitted = None

    def native_route(self):
        logits = self.gate(self.x)[0]
        p, ids = self.router.select_experts(
            hidden_states=self.x,
            router_logits=logits,
            topk_indices_dtype=torch.int32,
            input_ids=None,
        )
        return logits, p, ids

    def refresh(self, supplied=None):
        """Rebuild only the oracle's supplied information, always outside timing."""
        if not self.tag.startswith("free_") and supplied is None:
            return
        logits, p, ids = self.native_route()
        if supplied is not None:
            p, ids = supplied
        desc = NATIVE_PREP(ids, self.cfg, len(ids), 8, 64, None)
        if self.frozen is None:
            self.frozen = (logits, p, ids, desc)
        else:
            for a, b in zip(self.frozen[:3] + self.frozen[3], (logits, p, ids) + desc):
                if a is not None:
                    a.copy_(b)

    def select_custom(self, hidden_states, **_):
        _, p, ids, self.emitted = custom_routes(hidden_states, self.gate.weight, self.cfg, self.tag)
        return p, ids

    def prepare(self, ids, config, num_tokens, top_k, experts, expert_map, **kwargs):
        tag = self.tag
        if self.cfg["BLOCK_SIZE_M"] != config["BLOCK_SIZE_M"] or expert_map is not None:
            raise RuntimeError("Unexpected experimental metadata contract")
        if tag in {"B", "C", "C_parallel"}:
            return standalone(ids, config)
        if tag in {"D", "D_parallel"}:
            return self.emitted
        if tag in {"E", "custom_native"}:
            return grouped(ids, config)
        if tag in {"direct", "custom_direct"}:
            return direct(ids, config)
        if tag == "H":
            return self.reuse(ids, config["BLOCK_SIZE_M"], 64, None)
        if tag == "F":
            return fused_globalize_align_block_size(
                ids.long(), self.receive_count, 0, 64, 64, config["BLOCK_SIZE_M"]
            )[1:4]
        if tag == "G":
            module = importlib.import_module(
                "vllm_main_integration.01_standalone_metadata.small_align"
            )
            bm = config["BLOCK_SIZE_M"]
            if not module.supports_small_align(
                ids, bm, experts, expert_map, None, kwargs.get("ignore_invalid_experts", False)
            ):
                # This experimental arm always groups. The actual branch's fallback is G_native.
                return grouped(ids, config)
            desc = allocate_assignment(ids, config)
            module.small_align(ids, bm, *desc)
            return desc
        if tag.startswith("policy"):
            make, _, mask = self.adaptive
            return make(ids, config, {"policy_direct": 0, "policy_group": 511}.get(tag, mask))
        if tag.startswith("free_"):
            return self.frozen[3]
        return NATIVE_PREP(ids, config, num_tokens, top_k, experts, expert_map, **kwargs)

    @contextmanager
    def active(self, *, supplied=False, override=True):
        from vllm.model_executor.layers.fused_moe import override_config

        with ExitStack() as stack:
            if override:
                stack.enter_context(override_config(self.cfg))
            if self.tag in CUSTOM or self.tag == "free_all" or supplied:
                replace(
                    stack, self.gate, "forward", lambda hidden_states: (hidden_states[:, :64], None)
                )
            if self.tag in CUSTOM and not supplied:
                replace(stack, self.router, "select_experts", self.select_custom)
            elif self.tag in {"free_select", "free_all"} or supplied:
                replace(stack, self.router, "select_experts", lambda **kw: self.frozen[1:3])
            if self.tag == "G_native":
                replace(stack, OPS, "moe_align_block_size", patched_align())
            elif self.tag != "A":
                replace(stack, EXPERTS, "_prepare_expert_assignment", self.prepare)
            if self.tag.startswith("policy"):
                replace(stack, EXPERTS, "invoke_fused_moe_triton_kernel", self.adaptive[1])
            yield self.forward


def guarded_default(shape):
    return dict(OPS.try_get_optimal_moe_config((64, 2048, 2048), (64, 2048, 1024), 8, None, shape))


def choices(t):
    base = guarded_default(t)
    tiles = [base]
    if path := os.environ.get("PHASEMOE_TILES_JSON"):
        configs = json.loads(Path(path).read_text(encoding="utf8"))
        if not isinstance(configs, list) or not configs:
            raise ValueError("PHASEMOE_TILES_JSON must contain a nonempty list of tile configs")
        for candidate in configs:
            cfg = dict(base, **candidate)
            if cfg not in tiles:
                tiles.append(cfg)
        return tiles
    for bm, bn, bk in [(16, 64, 32), (16, 64, 64), (16, 128, 64), (32, 64, 32)]:
        cfg = dict(
            base,
            BLOCK_SIZE_M=bm,
            BLOCK_SIZE_N=bn,
            BLOCK_SIZE_K=bk,
            GROUP_SIZE_M=1,
            num_warps=4,
            num_stages=2,
        )
        if cfg not in tiles:
            tiles.append(cfg)
    return tiles
