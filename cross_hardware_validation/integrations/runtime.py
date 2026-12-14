"""Process-local modifications to the pinned vLLM custom MoE operator.

All mutable route tensors live in one Python call frame during eager execution
or graph capture. Replays depend only on the current hidden states, parameters
and vLLM's device padding mask. No installation or capture logic runs on replay.
"""

import hashlib
import inspect
import textwrap
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import torch
from vllm.model_executor.layers.fused_moe.experts import triton_moe as experts
from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

from .padded import integrated

DIGESTS = {
    "triton_moe.py": "e5f80b1b101559711d4e02787d967bf1a1b950f6e3e5347ff6bac3715ba81291",
    "moe_runner.py": "3dd19a101628de463300d1193f481cfc3f971395608e617095ae460ec0960fa1",
    "model_runner.py": "ad382bb753b39201387e75a6af69bde398bbef7b74669da09f01705446873a8c",
}


def rewrite(method, edits, runtime):
    """Compile only a known pinned method, with audited call sites redirected."""
    fn = inspect.unwrap(method)
    path = Path(inspect.getfile(fn))
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[path.name]:
        raise RuntimeError(f"Unverified upstream source {path}")
    source = textwrap.dedent(inspect.getsource(method))
    for before, after, count in edits:
        if source.count(before) != count:
            raise RuntimeError(f"Upstream method changed at {before!r}")
        source = source.replace(before, after)
    scope = dict(fn.__globals__, _pm=runtime)
    exec(compile(source, str(path), "exec", dont_inherit=True), scope)
    return scope[fn.__name__]


@dataclass
class Frame:
    layer: int
    eligible: bool
    ids: torch.Tensor | None = None
    emitted: tuple | None = None
    path: str = "other"
    active: bool = False


class Runtime:
    def __init__(self, setup, compatible, device):
        self.setup = setup
        self.action = setup["action"]
        self.tile = setup["tile"]
        self.device = device
        self.compatible = compatible
        self.frame = ContextVar("phase_layer")
        self.trace = None
        self.backends = set()
        self.capture_layers = set()
        self.used_layers = set()
        self.owner = None
        if self.action == "D":
            reader = import_module("implicit_grouping.01_owner_reproduction.owner")
            prefix = reader.reader(2).row_addressing
            # Each -1 represents padding. Two masked tokens must not own one
            # another's slots during dummy graph capture or padding replay.
            guarded = prefix.replace(
                "tl.where(same, peer_slots", "tl.where(same & (off_experts >= 0), peer_slots"
            )
            assert guarded != prefix
            self.owner = reader.build_owner(op=reader.OPS, row_addressing=guarded)
        if self.action == "C":
            from vllm_main_integration.benchmarks.variants import standalone

            self.build = standalone

    def status(self):
        return dict(
            variant=self.setup["variant"],
            action=self.action,
            tile=self.tile,
            compatible=self.compatible,
            backends=sorted(self.backends),
            used_layers=sorted(self.used_layers),
            capture_layers=sorted(self.capture_layers),
            diagnostic=self.trace is not None,
            sm=list(torch.cuda.get_device_capability(self.device)),
        )

    def eligible(self, runner, x, compute):
        if not (
            self.compatible
            and x.shape == (2, 2048)
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.is_contiguous()
            and type(compute) is experts.TritonExperts
        ):
            return False
        routed = runner.routed_experts
        router = runner.router
        w1, w2 = routed.w13_weight, routed.w2_weight
        return (
            runner.gate is not None
            and not runner._fse_fuse_gate
            and runner.gate.weight.shape == (64, 2048)
            and runner.gate.weight.dtype == torch.bfloat16
            and runner.gate.weight.is_contiguous()
            and type(router) is FusedTopKRouter
            and router.top_k == 8
            and not router.renormalize
            and router.scoring_func == "softmax"
            and runner._shared_experts is None
            and not runner.is_monolithic
            and routed.expert_map is None
            and not routed.use_ep
            and w1.shape == (64, 2048, 2048)
            and w2.shape == (64, 2048, 1024)
            and w1.dtype == w2.dtype == torch.bfloat16
            and compute.quant_dtype is None
            and compute._lora_context is None
            and not experts._weights_host_resident(w1, w2)
        )

    def forward(self, runner, hidden_states, *args, **kwargs):
        kernel = getattr(runner.routed_experts.quant_method, "moe_kernel", None)
        compute = getattr(kernel, "fused_experts", None)
        self.backends.add(type(compute).__name__)
        frame = Frame(runner.layer_id, self.eligible(runner, hidden_states, compute))
        token = self.frame.set(frame)
        try:
            if self.trace is not None:
                self.trace.begin_layer(frame.layer)
            result = self.original(runner, hidden_states, *args, **kwargs)
            if frame.active or (frame.eligible and self.action == "A"):
                self.used_layers.add(frame.layer)
                if torch.cuda.is_current_stream_capturing():
                    self.capture_layers.add(frame.layer)
            if self.trace is not None:
                self.trace.end_layer(frame, hidden_states.shape[0])
            return result
        finally:
            self.frame.reset(token)

    def gate(self, runner, hidden_states):
        frame = self.frame.get()
        if not frame.eligible or self.action != "E":
            return runner.gate(hidden_states)
        frame.emitted = integrated(
            hidden_states, runner.gate.weight, self.tile, get_moe_padding_mask(2)
        )
        return frame.emitted[0], None

    def select(self, runner, **kwargs):
        frame = self.frame.get()
        if frame.emitted is None:
            probs, ids = runner.router.select_experts(**kwargs)
        else:
            _, probs, ids, _ = frame.emitted
        frame.ids = ids
        return probs, ids

    def config(self, *args, **kwargs):
        frame = self.frame.get(None)
        if frame is not None and frame.eligible and self.action != "stock":
            return dict(self.tile)
        return experts.try_get_optimal_moe_config(*args, **kwargs)

    def prepare(self, ids, config, t, k, e, expert_map, **kwargs):
        frame = self.frame.get(None)

        def native():
            return experts._prepare_expert_assignment(ids, config, t, k, e, expert_map, **kwargs)

        if frame is None:
            return native()
        frame.ids = ids
        active = (
            frame.eligible
            and (t, k, e) == (2, 8, 64)
            and expert_map is None
            and not any(kwargs.values())
            and ids.is_contiguous()
            and ids.dtype == torch.int32
        )
        if active and self.action == "E":
            if frame.emitted is None or ids is not frame.emitted[2]:
                raise RuntimeError("Integrated router ID contract changed")
            desc = frame.emitted[3]
        elif active and self.action == "C":
            desc = self.build(ids, config)
        elif active and self.action == "B":
            # Native grouped leg of _prepare_expert_assignment at equality.
            desc = experts.moe_align_block_size(ids, config["BLOCK_SIZE_M"], e, None)
        else:
            desc = native()
        frame.active = active and self.action in ("B", "C", "D", "E")
        frame.path = "direct" if desc[0] is None else "grouped"
        if frame.active and self.action == "D":
            if desc[0] is not None:
                raise RuntimeError("Unexpected grouped descriptor in owner path")
            frame.path = "owner"
        return desc

    def invoke(self, *args, **kwargs):
        frame = self.frame.get(None)
        if self.owner is not None and frame is not None and frame.active:
            return self.owner(*args, **kwargs)
        return experts.invoke_fused_moe_triton_kernel(*args, **kwargs)

    def apply(self):
        if self.action == "stock" and self.trace is None:
            return
        self.original = rewrite(
            MoERunner._forward_impl,
            [
                (
                    "router_logits, _ = self.gate(hidden_states)",
                    "router_logits, _ = _pm.gate(self, hidden_states)",
                    1,
                )
            ],
            self,
        )
        select = rewrite(
            MoERunner._apply_quant_method,
            [("self.router.select_experts(", "_pm.select(self,", 2)],
            self,
        )
        kernels = rewrite(
            experts.TritonExperts.apply,
            [
                ("try_get_optimal_moe_config(", "_pm.config(", 1),
                ("_prepare_expert_assignment(", "_pm.prepare(", 1),
                ("invoke_fused_moe_triton_kernel(", "_pm.invoke(", 2),
            ],
            self,
        )
        if self.trace is not None:
            from vllm.v1.worker.gpu.model_runner import GPUModelRunner

            GPUModelRunner.execute_model = rewrite(
                GPUModelRunner.execute_model,
                [
                    (
                        "self.step_timing.forward_start()",
                        "self.step_timing.forward_start(); _pm.trace.begin_step(dummy_run)",
                        1,
                    ),
                    (
                        "self.kv_connector.finish_forward()",
                        "_pm.trace.end_step(dummy_run, input_batch, batch_desc); "
                        "self.kv_connector.finish_forward()",
                        1,
                    ),
                ],
                self,
            )

        def wrapped(runner, *args, **kwargs):
            return self.forward(runner, *args, **kwargs)

        MoERunner._forward_impl = wrapped
        MoERunner._apply_quant_method = select
        experts.TritonExperts.apply = kernels


def install(cfg, setup):
    hf = cfg.model_config.hf_config
    device = torch.device("cuda", torch.cuda.current_device())
    compatible = (
        hf.model_type == "olmoe"
        and hf.hidden_size == 2048
        and hf.intermediate_size == 1024
        and hf.num_experts == 64
        and hf.num_experts_per_tok == 8
        and not hf.norm_topk_prob
        and cfg.parallel_config.world_size == cfg.parallel_config.data_parallel_size == 1
        and cfg.lora_config is None
        and cfg.model_config.quantization is None
        and cfg.model_config.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(device) in ((8, 9), (9, 0))
    )
    runtime = Runtime(setup, compatible, device)
    if setup["diagnostic"]:
        from .diagnostic import Trace

        runtime.trace = Trace(
            runtime, hf.num_hidden_layers, cfg.scheduler_config.max_num_batched_tokens
        )
    runtime.apply()
    return runtime
