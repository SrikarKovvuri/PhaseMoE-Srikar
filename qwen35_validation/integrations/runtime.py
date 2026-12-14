"""Worker-local hooks around Qwen's original shared+routed MLP and modular experts."""

import hashlib
import inspect
import textwrap
from contextvars import ContextVar
from pathlib import Path

import torch
from vllm.model_executor.layers.fused_moe.experts import triton_moe
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def check(fn, digest):
    path = Path(inspect.getfile(inspect.unwrap(fn)))
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Unverified vLLM source {path}")
    return path


def hook_runner(trace):
    # These boundaries surround all three branches (full, piecewise, eager).
    original = GPUModelRunner.execute_model
    path = check(original, "ad382bb753b39201387e75a6af69bde398bbef7b74669da09f01705446873a8c")
    source = textwrap.dedent(inspect.getsource(original))
    for anchor, replacement in (
        (
            "self.step_timing.forward_start()",
            "self.step_timing.forward_start(); _trace.begin_step(dummy_run, input_batch)",
        ),
        (
            "self.kv_connector.finish_forward()",
            "_trace.end_step(dummy_run, input_batch, batch_desc); "
            "self.kv_connector.finish_forward()",
        ),
    ):
        if source.count(anchor) != 1:
            raise RuntimeError("vLLM model runner boundary changed")
        source = source.replace(anchor, replacement)
    scope = dict(inspect.unwrap(original).__globals__, _trace=trace)
    exec(compile(source, str(path), "exec", dont_inherit=True), scope)
    GPUModelRunner.execute_model = scope["execute_model"]


class Runtime:
    def __init__(self, cfg, setup):
        self.setup = setup
        self.arm = setup["arm"]
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.used_layers, self.capture_layers = set(), set()
        self.captured_by_t = {}
        self.scheduler = None
        self.backends, self.routes, self.options = {}, {}, {}
        self.current = ContextVar("qwen_runner_layer", default=None)
        self.trace = None
        hf = cfg.model_config.hf_text_config
        signature = (
            hf.model_type,
            hf.num_hidden_layers,
            hf.hidden_size,
            hf.num_experts,
            hf.num_experts_per_tok,
            hf.moe_intermediate_size,
        )
        if (
            signature != ("qwen3_5_moe_text", 40, 2048, 256, 8, 512)
            or hf.shared_expert_intermediate_size <= 0
            or cfg.model_config.dtype != torch.bfloat16
            or cfg.parallel_config.world_size != 1
            or cfg.parallel_config.data_parallel_size != 1
            or cfg.model_config.quantization is not None
            or cfg.lora_config is not None
            or cfg.speculative_config is not None
        ):
            raise RuntimeError(f"Unsupported Qwen deployment {signature}")
        if setup["diagnostic"]:
            from .trace import Trace

            self.trace = Trace(self, cfg.scheduler_config.max_num_batched_tokens)
            hook_runner(self.trace)
            self.hook_routes()
        if self.arm not in ("A", "B"):
            from qwen35_validation.benchmarks.kernel.patch import install

            self.patches = install(
                self.arm, setup["tile"], self.observe, eligible_sizes=setup["eligible_sizes"]
            )
        elif not self.trace:
            return
        else:
            self.watch_native_triton()
        self.hook_block()

    def inventory(self, model):
        for module in model.modules():
            if isinstance(module, Qwen3NextSparseMoeBlock):
                self.inspect_block(module, module.experts.layer_id)

    def mark(self, tag, capture):
        if self.trace is not None:
            return self.trace.mark(tag, capture)
        # Post-trial telemetry without operator probes or graph recapture.
        if tag is not None:
            if self.scheduler is not None or capture is not None:
                raise ValueError("Unexpected nested scheduler probe")
            from .trace import SchedulerTrace

            self.scheduler = SchedulerTrace(self, tag)
            self.saved_execute = GPUModelRunner.execute_model
            hook_runner(self.scheduler)
            return tag
        if self.scheduler is None:
            raise ValueError("Scheduler probe not started")
        GPUModelRunner.execute_model = self.saved_execute
        completed, self.scheduler = self.scheduler, None
        return completed.write()

    def status(self):
        return dict(
            arm=self.arm,
            variant=self.arm,
            tile=self.setup["tile"],
            diagnostic=self.trace is not None,
            backends=self.backends,
            routing=self.routes,
            triton_configs=self.options,
            capture_layers=sorted(self.capture_layers),
            captured_by_t={k: sorted(v) for k, v in self.captured_by_t.items()},
            eligible_sizes=self.setup["eligible_sizes"],
            used_layers=sorted(self.used_layers),
            sm=list(torch.cuda.get_device_capability(self.device)),
            gpu=torch.cuda.get_device_name(self.device),
            allocated_bytes=torch.cuda.memory_allocated(self.device),
            reserved_bytes=torch.cuda.memory_reserved(self.device),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            free_total_bytes=list(torch.cuda.mem_get_info(self.device)),
        )

    def observe(self, t, path, activated, reason):
        layer = self.current.get()
        if layer is None:
            return
        if activated:
            if t == 8:
                self.used_layers.add(layer)
            if torch.cuda.is_current_stream_capturing():
                self.captured_by_t.setdefault(str(t), set()).add(layer)
                if t == 8:
                    self.capture_layers.add(layer)
        if self.trace is not None:
            self.trace.path = str(path), bool(activated), str(reason or "")

    def watch_native_triton(self):
        native = triton_moe._prepare_expert_assignment

        def record(*args, **kwargs):
            desc = native(*args, **kwargs)
            self.options[str(args[2])] = dict(args[1])
            self.observe(args[2], "direct" if desc[0] is None else "grouped", False, "automatic")
            return desc

        triton_moe._prepare_expert_assignment = record

    def hook_routes(self):
        # Both the BF16 SM90 CuTeDSL implementation and Triton accept the same
        # post-selection modular arguments. Copy before any expert work.
        native = RoutedExperts.forward_modular
        check(native, "43eed006bb609db7b18415a669d5fed4dbe7173cbe00ad187c8272621665e377")

        def modular(module, x, topk_weights, topk_ids, *args, **kwargs):
            layer = self.current.get()
            if layer is not None:
                self.trace.record_routes(layer, topk_weights, topk_ids)
            return native(module, x, topk_weights, topk_ids, *args, **kwargs)

        RoutedExperts.forward_modular = modular

    def inspect_block(self, block, layer):
        if (
            block.shared_expert is None
            or block.is_fused_shared_expert_enabled
            or block.replicate_shared_expert
        ):
            raise RuntimeError("Expected a separate gated shared expert")
        self.inspect_runner(block.experts, layer)
        self.routes[str(layer)].update(
            shared=type(block.shared_expert).__name__,
            shared_gate=type(block.shared_expert_gate).__name__,
        )

    def inspect_runner(self, runner, layer):
        method = runner.routed_experts.quant_method
        compute = getattr(getattr(method, "moe_kernel", None), "fused_experts", None)
        if (
            runner.is_monolithic
            or runner._shared_experts is None
            or runner.gate is None
            or runner.gate.weight.shape != (256, 2048)
            or runner.router.top_k != 8
            or (self.arm not in ("A", "B") and type(runner.router) is not FusedTopKRouter)
            or runner.routed_experts.use_ep
        ):
            raise RuntimeError("Expected modular Qwen execution with separate gated shared expert")
        self.backends[str(layer)] = type(compute).__name__
        self.routes[str(layer)] = dict(
            gate=type(runner.gate).__name__,
            gate_dtype=str(runner.gate.weight.dtype),
            router=type(runner.router).__name__,
            renormalize=bool(runner.router.renormalize),
            scoring=getattr(runner.router, "scoring_func", None),
        )

    def hook_block(self):
        eager_reference = self.setup["states"] is not None
        if eager_reference:
            native = Qwen3NextSparseMoeBlock.forward
            check(native, "d52cda88976e79713a4ade993c5e4458a2f55cdafd522205eb893496eb819425")
        else:
            native = MoERunner._forward_impl
            check(native, "3dd19a101628de463300d1193f481cfc3f971395608e617095ae460ec0960fa1")

        def block(module, hidden_states, *args, **kwargs):
            # Collect actual combined outputs only for eager reference capture.
            # Graph deployments bind the layer inside the opaque op, including
            # when capture happens after Python model tracing has completed.
            layer = module.experts.layer_id if eager_reference else module.layer_id
            if str(layer) not in self.backends:
                if eager_reference:
                    self.inspect_block(module, layer)
                else:
                    self.inspect_runner(module, layer)
            token = self.current.set(layer)
            try:
                if self.trace is not None:
                    self.trace.begin_block(layer, hidden_states, self.backends[str(layer)])
                y = native(module, hidden_states, *args, **kwargs)
                if self.trace is not None:
                    self.trace.end_block(layer, y if eager_reference else hidden_states)
                return y
            finally:
                self.current.reset(token)

        if eager_reference:
            Qwen3NextSparseMoeBlock.forward = block
        else:
            MoERunner._forward_impl = block
