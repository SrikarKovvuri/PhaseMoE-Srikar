"""One vLLM model-factory OLMoE block with the checkpoint's runtime weight layout."""

import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

# The process group outlives individual resident layers and polls its rendezvous file.
_rank_store = None


class ModelBlock:
    """Build the registered Transformers MoE factory on one rank, outside timing."""

    def __init__(self, w1, w2, router, snapshot=None):
        from transformers.models.olmoe.modeling_olmoe import OlmoeConfig, OlmoeSparseMoeBlock
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.distributed import init_distributed_environment, initialize_model_parallel
        from vllm.engine.arg_utils import EngineArgs
        from vllm.model_executor.layers.fused_moe import FusedMoEFactory
        from vllm.model_executor.models.transformers.fusers.moe import MoEBlockFuser
        from vllm.model_executor.models.transformers.moe import TransformersRoutedExperts
        from vllm.v1.worker.workspace import (
            init_workspace_manager,
            is_workspace_manager_initialized,
        )

        self.cfg = (
            EngineArgs(
                model=str(snapshot),
                skip_tokenizer_init=True,
                max_model_len=128,
                max_num_seqs=8,
                max_num_batched_tokens=128,
                dtype="bfloat16",
            ).create_engine_config()
            if snapshot is not None
            else VllmConfig()
        )
        global _rank_store
        with set_current_vllm_config(self.cfg):
            if not torch.distributed.is_initialized():
                _rank_store = tempfile.TemporaryDirectory(prefix="phasemoe-local-rank-")
                store = Path(_rank_store.name, "single-rank-init").as_uri()
                init_distributed_environment(1, 0, store, 0)
                initialize_model_parallel(1, 1)
            if not is_workspace_manager_initialized():
                init_workspace_manager(w1.device)
            # Matching the real implementation preserves both fuser eligibility and gate dtype.
            with torch.device("meta"):
                hf_config = (
                    self.cfg.model_config.hf_config
                    if snapshot is not None
                    else OlmoeConfig(num_experts=w1.shape[0], norm_topk_prob=False)
                )
                block = OlmoeSparseMoeBlock(hf_config).bfloat16()
            fuser = MoEBlockFuser.match(block, "experts")
            if fuser is None or fuser.scoring_func != "softmax" or fuser.renormalize is not False:
                raise RuntimeError(f"Unexpected OLMoE model-fuser match: {fuser}")
            self.fuser = fuser
            with torch.device(w1.device):
                gate = fuser.gate(block, "model.layers.0.mlp", fuser.router_dtype)
                runner = FusedMoEFactory(
                    num_experts=w1.shape[0],
                    top_k=8,
                    hidden_size=2048,
                    intermediate_size=1024,
                    params_dtype=torch.bfloat16,
                    renormalize=False,
                    prefix="model.layers.0.mlp",
                    activation="silu",
                    has_bias=False,
                    is_fused_checkpoint_transposed=block.experts.is_transposed,
                    routed_experts_cls=TransformersRoutedExperts,
                    scoring_func=fuser.scoring_func,
                    gate=gate,
                    router_logits_dtype=fuser.router_dtype,
                )
            experts = runner.routed_experts
            gate.weight.data = router
            experts.w13_weight.data = w1
            experts.w2_weight.data = w2
            for module in (gate, experts):
                method = getattr(module, "quant_method", None)
                if method is not None:
                    method.process_weights_after_loading(module)
            runner.process_weights_after_loading()
            block.experts = runner
            fuser.rewrite_forward(block)
            self.block = block.eval()
            self.runner = runner

    def describe(self):
        runner = self.runner

        def cls(obj):
            return type(obj).__module__ + "." + type(obj).__name__

        kernel = runner.routed_experts.quant_method.moe_kernel
        return dict(
            gate=cls(runner.gate),
            router=cls(runner.router),
            router_dtype=str(self.fuser.router_dtype),
            renormalize=self.fuser.renormalize,
            experts=cls(runner.routed_experts),
            backend=runner.routed_experts.quant_method.unquantized_backend.value,
            expert_kernel=cls(kernel),
            compute=cls(kernel.fused_experts),
            prepare_finalize=cls(kernel.prepare_finalize),
            routed_block=cls(self.block),
            parallel_world_size=1,
        )

    @contextmanager
    def context(self, t):
        """Use once per live shape around warmup, graph capture and all timing."""
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context

        with set_current_vllm_config(self.cfg), set_forward_context(None, self.cfg, num_tokens=t):
            yield

    def bind(self, x, cfg=None):
        """The caller enters context(T) outside timing; expert workspace is native."""
        from vllm.model_executor.layers.fused_moe import override_config

        inp = x.unsqueeze(0)

        def run():
            with override_config(cfg) if cfg is not None else nullcontext():
                return self.block(inp).reshape_as(x)

        return run
