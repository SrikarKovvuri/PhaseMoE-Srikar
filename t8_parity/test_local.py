"""Check register rearrangements, masks, graph replay and FP32 error."""
import json
import torch

from t8_parity.fused import project, combine
from t8_serving.validate import interleave


@torch.inference_mode()
def run():
    torch.manual_seed(987)
    def rand(*shape):
        return torch.empty(shape,device="cuda",dtype=torch.bfloat16).normal_(0,0.03)
    x,w1,w2 = rand(8,2048),rand(256,1024,2048),rand(256,2048,512)
    bank = interleave(w1)
    ids = torch.arange(64,device="cuda",dtype=torch.int32).reshape(8,8)
    p = torch.rand((8,8),device="cuda")
    versions = [(32,128,4),(8,128,4),(1,128,4),(16,128,4),(8,64,3),(8,128,3)]
    results={}
    for cfg in versions:
        r,k,s = cfg
        m,d,y = rand(64,512),rand(64,2048),rand(8,2048)
        def fire():
            handle=project(x,bank,m,ids,False,r,1,k,s)
            project(m,w2,d,ids,True)
            combine(d,p,ids,y,"fma")
            return handle
        handle=fire()
        print(json.dumps(dict(config=cfg,regs=handle.n_regs,shared=handle.metadata.shared,
            barrier=handle.asm["ptx"].count("bar.sync"))),flush=True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
            fire()
        results[cfg]=g,m,d,y
    for case in range(12):
        x.normal_()
        ids.copy_(torch.rand(8,256,device="cuda").topk(8).indices.int())
        if case == 0:
            ids.copy_(torch.arange(8,device="cuda").expand(8,8))
        if case == 1:
            ids.copy_(torch.arange(64,device="cuda").reshape(8,8))
        if case >= 2:
            ids[(case-2):] = -1
        if case==11:
            ids[::2,::2]=-1
        p.copy_(torch.randn_like(p).softmax(-1)).masked_fill_(ids<0,float("nan"))
        ref = torch.zeros_like(x,dtype=torch.float32)
        for t in range(8):
            active = ids[t]>=0
            if not active.any():
                continue
            experts=ids[t,active].long()
            gate,up=(w1[experts].float() @ x[t].float()).chunk(2,-1)
            mid=(torch.nn.functional.silu(gate)*up).bfloat16().float()
            down=torch.bmm(w2[experts].float(),mid.unsqueeze(-1)).squeeze(-1).bfloat16()
            ref[t]=(down.float()*p[t,active,None]).sum(0)
        for cfg,(graph,mid,down,out) in results.items():
            for tmp in (mid,down,out):
                tmp.fill_(float("nan"))
            graph.replay()
            assert torch.isfinite(out).all()
            pad=ids.flatten()<0
            assert (down[pad]==0).all() and (mid[pad]==0).all()
            if cfg==versions[0]:
                base=(mid,down,out)
            assert all(torch.equal(a,b) for a,b in zip(base,(mid,down,out)))
        err=float((out.float()-ref).norm()/ref.norm().clamp_min(1e-8))
        assert err<0.01,err
        print(json.dumps(dict(case=case,live=int((ids>=0).sum()),relative_l2=err,exact_layouts=len(results))),flush=True)


if __name__=="__main__":
    torch.backends.cuda.matmul.allow_tf32=False
    print(json.dumps(dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__))))
    with torch.cuda.stream(torch.cuda.Stream()):
        run()

