"""Construct precisely the sparse MLP used by Qwen3_5DecoderLayer at TP=1."""

import json
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from copy import copy
from pathlib import Path

import torch
from safetensors import safe_open

_rank_store = None


def load_weights(model, layer, width, synthetic):
    """Return gate-first tensor layout; no backend-packed tensors escape here."""
    if synthetic:
        rng = torch.Generator(device="cuda").manual_seed(23110 + 256)

        def random(*shape):
            return torch.empty(shape, dtype=torch.bfloat16, device="cuda").normal_(
                0, 0.015, generator=rng
            )

        return (
            random(256, 2 * width, 2048),
            random(256, 2048, width),
            random(256, 2048),
            random(1024, 2048),
            random(2048, 512),
            random(1, 2048),
        )

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{layer}.mlp."
    buckets = defaultdict(list)
    for suffix in (
        "experts.gate_up_proj",
        "experts.down_proj",
        "gate.weight",
        "shared_expert.gate_proj.weight",
        "shared_expert.up_proj.weight",
        "shared_expert.down_proj.weight",
        "shared_expert_gate.weight",
    ):
        buckets[index[prefix + suffix]].append(suffix)
    tensors = {}
    for name, suffixes in buckets.items():
        with safe_open(model / name, framework="pt", device="cpu") as shard:
            for suffix in suffixes:
                tensors[suffix] = shard.get_tensor(prefix + suffix).cuda()
    weights = (
        tensors["experts.gate_up_proj"],
        tensors["experts.down_proj"],
        tensors["gate.weight"],
        torch.cat([tensors[f"shared_expert.{p}_proj.weight"] for p in ("gate", "up")]),
        tensors["shared_expert.down_proj.weight"],
        tensors["shared_expert_gate.weight"],
    )
    if not all(x.dtype == torch.bfloat16 and x.is_contiguous() for x in weights):
        raise TypeError("Expected original contiguous BF16 Qwen checkpoint tensors")
    return weights


def distributed():
    global _rank_store
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized

    if not torch.distributed.is_initialized():
        _rank_store = tempfile.TemporaryDirectory(prefix="qwen-local-rank-")
        store = Path(_rank_store.name, "single-rank-init").as_uri()
        init_distributed_environment(1, 0, store, 0)
        initialize_model_parallel(1, 1)
    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda", torch.cuda.current_device()))


class Native:
    def __init__(self, model, layer, width, weights, backend):
        from vllm.config import set_current_vllm_config
        from vllm.engine.arg_utils import EngineArgs
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
        from vllm.utils.torch_utils import set_default_torch_dtype

        self.cfg = EngineArgs(
            model=str(model),
            skip_tokenizer_init=True,
            max_model_len=2048,
            max_num_seqs=8,
            max_num_batched_tokens=2048,
            language_model_only=True,
            moe_backend=backend,
            dtype="bfloat16",
        ).create_engine_config()
        hf = self.cfg.model_config.hf_text_config
        actual = (
            hf.model_type,
            hf.num_hidden_layers,
            hf.hidden_size,
            hf.num_experts,
            hf.num_experts_per_tok,
            hf.moe_intermediate_size,
            hf.shared_expert_intermediate_size,
        )
        if actual != ("qwen3_5_moe_text", 40, 2048, 256, 8, 512, 512):
            raise ValueError(actual)
        if width != 512:
            # Keep the real checkpoint configuration pristine across factories.
            self.cfg.model_config.hf_text_config = copy(hf)
            self.cfg.model_config.hf_text_config.moe_intermediate_size = width
        with set_current_vllm_config(self.cfg), set_default_torch_dtype(torch.bfloat16):
            distributed()
            with torch.device("cuda"):
                block = Qwen3NextSparseMoeBlock(
                    vllm_config=self.cfg, prefix=f"language_model.model.layers.{layer}.mlp"
                )
            self.block = block.eval()
            self.runner = runner = block.experts
            routed = runner.routed_experts
            if block.shared_expert is None or block.replicate_shared_expert:
                raise RuntimeError("Unexpected shared expert placement")
            destinations = (
                routed.w13_weight,
                routed.w2_weight,
                block.gate.weight,
                block.shared_expert.gate_up_proj.weight,
                block.shared_expert.down_proj.weight,
                block.shared_expert_gate.weight,
            )
            # Each backend owns its parameters. Automatic CuTeDSL repacking must
            # never mutate the original data used by Triton and the FP32 oracle.
            for dst, src in zip(destinations, weights, strict=True):
                if dst.shape != src.shape or dst.dtype != src.dtype:
                    raise ValueError((dst.shape, src.shape, dst.dtype, src.dtype))
                dst.copy_(src)
            process_weights_after_loading(self.block, self.cfg.model_config, torch.device("cuda"))
            self.weights = weights[:3]
            self.shared = weights[3:]
            method = routed.quant_method
            compute = method.moe_kernel.fused_experts
            self.info = dict(
                backend=method.unquantized_backend.value,
                compute=type(compute).__name__,
                block=type(block).__name__,
                router=type(runner.router).__name__,
                gate=type(block.gate).__name__,
                renormalize=bool(runner.router.renormalize),
                scoring=runner.router.scoring_func,
                shared=type(block.shared_expert).__name__,
                gate_dtype=str(block.gate.weight.dtype),
                top_k=runner.router.top_k,
                processed_shapes=[list(w.shape) for w in (routed.w13_weight, routed.w2_weight)],
                processed_strides=[list(w.stride()) for w in (routed.w13_weight, routed.w2_weight)],
            )
            if (
                runner.is_monolithic
                or runner._shared_experts is None
                or routed.use_ep
                or self.info["top_k"] != 8
                or not self.info["renormalize"]
                or self.info["scoring"] != "softmax"
                or backend == "triton"
                and (
                    self.info["compute"] != "TritonExperts"
                    or self.info["router"] != "FusedTopKRouter"
                )
            ):
                raise RuntimeError(self.info)

    @contextmanager
    def context(self, t):
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context

        with set_current_vllm_config(self.cfg), set_forward_context(None, self.cfg, num_tokens=t):
            yield

    def execute(self, x, ids, weights):
        if ids is None:
            return self.block(x)
        return self.runner.routed_experts.forward_modular(x, weights, ids)

    def shared_mode(self, x):
        return self.runner._shared_experts._determine_shared_experts_order(x).name
