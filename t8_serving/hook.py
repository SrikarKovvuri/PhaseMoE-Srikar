"""Full-model experiment in the automatic SM90 path, installed before graph capture."""
import json
import os
from collections import Counter

from qwen35_validation.integrations.bridge import KEY


class Worker:
    def init_worker_extension(self):
        from qwen35_validation.integrations.runtime import Runtime
        rt = self._t8study = Runtime(self.vllm_config, json.loads(os.environ[KEY]))
        if not rt.setup["arm"]=="A" or rt.trace:
            raise ValueError("Expected automatic uninstrumented vLLM")
        rt.dispatches = Counter()
        rt.dispatch_sample = {}
        rt.hook_block()
        install(rt)

    def phasemoe_status(self):
        rt = self._t8study
        rt.inventory(self.get_model())
        result = rt.status()
        result.update(variant="stripe", dispatch_counts=dict(rt.dispatches),
                      dispatch_sample=rt.dispatch_sample)
        return result

    def phasemoe_mark(self, tag, capture=None):
        return self._t8study.mark(tag, capture)


def install(rt):
    import torch
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (
        FlashInferCuteDSLSm90Experts as Expert, MoEActivation)
    from qwen35_validation.integrations.runtime import check
    from t8_serving.packed import execute

    original = Expert.apply
    check(original, "810f6e04984d89b9b9c67ca150c1d10973feb90cc2df9bb7b043b1cbeb39d133")
    if torch.cuda.get_device_capability() != (9,0):
        raise ValueError("Hopper-only packed prototype")

    def dispatch(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                 global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
                 expert_tokens_meta, apply_router_weight_on_input):
        x, p, ids = hidden_states, topk_weights, topk_ids
        t = x.size(0)
        layer = rt.current.get()
        eligible = (
            t==8 and type(self) is Expert and self.topk==8
            and self.local_num_experts==256 and self.local_expert_offset==0
            and global_num_experts in (-1,256) and expert_map is None
            and a1q_scale is None and a2_scale is None and not apply_router_weight_on_input
            and activation==MoEActivation.SILU and self.activation_config.clamp_limit is None
            and x.shape==output.shape==(8,2048) and ids.shape==p.shape==(8,8)
            and w1.shape==(256,1024,2048) and w2.shape==(256,2048,512)
            and all(a.dtype==torch.bfloat16 for a in (x,w1,w2,output))
            and ids.dtype in (torch.int32,torch.int64) and p.dtype==torch.float32
            and all(a.device==x.device and a.is_contiguous() for a in (x,w1,w2,output,p,ids))
            and layer is not None and rt.routes[str(layer)]["router"]=="FusedTopKRouter"
        )
        if t==8:
            rt.dispatches["stripe" if eligible else "fallback8"]+=1
            if not rt.dispatch_sample or not eligible:
                rt.dispatch_sample = dict(x=list(x.shape), w1=list(w1.shape), w2=list(w2.shape),
                    ids=str(ids.dtype), scores=str(p.dtype), activation=str(activation),
                    layer=layer, global_experts=global_num_experts,
                    contiguous=[a.is_contiguous() for a in (x,w1,w2,output,p,ids)])
        if eligible:
            execute(x,w1,w2,p,ids.to(torch.int32),output)
            rt.observe(t,"stripe",True,"packed")
            return
        return original(self,output,x,w1,w2,p,ids,activation,global_num_experts,
                        expert_map,a1q_scale,a2_scale,workspace13,workspace2,expert_tokens_meta,
                        apply_router_weight_on_input)

    Expert.apply = dispatch

