"""Numerical control with changing input, padding and poisoned graph buffers."""
import json
import torch

from t8_dispatch.kernel import linear
from t8_serving.packed import project, execute

CFG = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128, GROUP_SIZE_M=1,
           num_warps=4, num_stages=4)


def interleave(w):
    g, u = w.chunk(2, 1)
    return torch.stack((u.unflatten(1, (16, 32)), g.unflatten(1, (16, 32))), 2).reshape_as(w)


@torch.inference_mode()
def check(vllm=False):
    torch.manual_seed(7203)
    device = "cuda"
    def rand(*dims):
        return torch.empty(dims, device=device, dtype=torch.bfloat16).normal_(0, 0.04)
    x, w1, w2 = rand(8,2048), rand(256,1024,2048), rand(256,2048,512)
    packed = interleave(w1)
    if vllm:
        from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
            interleave_w13_up_gate_for_flashinfer_cutedsl_sm90 as official)
        from vllm import _custom_ops as ops
        if not torch.equal(official(w1[:2]),packed[:2]):
            raise RuntimeError("Packed row order differs from the installed FlashInfer preparation")
    p = torch.rand((8,8),device=device).softmax(-1)
    ids = torch.arange(64,device=device,dtype=torch.int32).reshape(8,8)
    values = ids.clone()
    up, mid, down = rand(64,1024),rand(64,512),rand(64,2048)
    full = torch.empty_like(x)
    def run():
        project(x,packed,up,p,ids,False)
        if vllm:
            torch.ops._C.silu_and_mul(mid,up)
        else:
            g,u = up.chunk(2,1)
            mid.copy_(torch.nn.functional.silu(g)*u)
        project(mid,w2,down,p,ids,True)
        if vllm:
            execute(x,packed,w2,p,ids,full)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        run()
    summaries = []
    for idx, live_rows in enumerate((8,7,3,0,8,1,8)):
        x.normal_()
        values.copy_(torch.rand(8,256,device=device).topk(8).indices.int())
        if idx == 0:
            values.copy_(torch.arange(64,device=device).view(8,8))
        if idx == 4:
            values.copy_(torch.arange(8,device=device).expand(8,8))
        ids.copy_(values)
        ids[live_rows:] = -1
        if idx == 6:
            ids[::2,::2] = -1
        p.copy_(torch.randn_like(p).softmax(-1))
        p.masked_fill_(ids==-1,float("nan"))
        for buf in (up,mid,down,full):
            buf.fill_(float("nan"))
        graph.replay()
        # Compare every live row with the original unpadded, gate-first kernel.
        desc = (None, values.reshape(-1), ids.new_full((1,),1024))
        ref, ref2 = torch.empty_like(up), torch.empty_like(down)
        valid_p = p.nan_to_num()
        linear("stripe",x,w1,ref,valid_p,desc,False,CFG)
        ref[ids.flatten()==-1] = 0
        if vllm:
            hidden = torch.empty_like(mid)
            torch.ops._C.silu_and_mul(hidden,ref)
        else:
            g,u = ref.chunk(2,1)
            hidden = torch.nn.functional.silu(g)*u
        linear("stripe",hidden,w2,ref2,valid_p,desc,True,CFG)
        ref2[ids.flatten()==-1] = 0
        if not torch.equal(up,ref) or not torch.equal(down,ref2) or not torch.equal(mid,hidden):
            raise ValueError("Packed or masked projection mismatch")
        if vllm:
            expected = torch.empty_like(full)
            ops.moe_sum(ref2.view(8,8,2048),expected)
            if not torch.equal(full,expected):
                raise ValueError("Routed block mismatch")
        summaries.append(int((ids>=0).sum()))
    return dict(device=torch.cuda.get_device_name(),official_layout=vllm,
                active_slots=summaries,exact=True,graph=True)


if __name__=="__main__":
    import sys
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps(check("--vllm" in sys.argv)))

