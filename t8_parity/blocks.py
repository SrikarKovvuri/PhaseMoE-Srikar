"""Pretrained H100 comparison with separate development and held-out inputs."""
import gc
import inspect
import json
import os
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from statistics import mean,median
import time
import traceback
from unittest.mock import patch

import torch
from qwen35_validation.benchmarks.kernel import engine
from qwen35_validation.benchmarks.kernel.run import load
from qwen35_validation.benchmarks.kernel.design import load_cases,occupancy
from t8_serving.packed import execute as old
from t8_parity.fused import execute,project,combine

TILES = [(8,0,"fma",128,4),(8,0,"native",128,4),(32,0,"fma",128,4),
         (16,0,"fma",128,4),(1,0,"fma",128,4),(8,0,"fma",64,3),
         (8,0,"fma",128,3),(8,1,"fma",128,4),(8,2,"fma",128,4),(8,3,"fma",128,4)]
SEEN = set()


def log(kind,**values):
    with open("raw.jsonl","a") as f:
        print(json.dumps(dict(kind=kind,time=time.time(),**values),allow_nan=False),file=f)


def compiler(key,handle):
    if key in SEEN:
        return
    SEEN.add(key)
    ptx = handle.asm["ptx"]
    log("compiled",key=key,regs=handle.n_regs,shared=handle.metadata.shared,
        symbols={s:ptx.count(s) for s in ("bar.sync","wgmma.mma_async","shfl.sync","cp.async.","rcp.approx")})


def expert_cls():
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import FlashInferCuteDSLSm90Experts
    return FlashInferCuteDSLSm90Experts


class Bank(engine.Bank):
    @contextmanager
    def using(self,spec,t,record=None,padded=False):
        kind,cfg = spec
        if cfg is None:
            with super().using(spec,t,record,padded) as model:
                yield model
            return
        assert kind=="A" and t==8 and not padded
        cls=expert_cls()
        signature=inspect.signature(cls.apply)
        with self.auto.context(8):
            def call(*args,**kw):
                a=signature.bind(*args,**kw).arguments
                assert a["expert_map"] is None and not a["apply_router_weight_on_input"]
                params=[a[k] for k in ("hidden_states","w1","w2","topk_weights","topk_ids","output")]
                if cfg=="old":
                    old(*params)
                else:
                    fc1,fc2=execute(*params,cfg)
                    if record is not None:
                        compiler(str(cfg),fc1)
                        compiler("down",fc2)
                if record is not None:
                    record.update(active=False,path="packed",tile=None,custom_called=True,config=cfg)
            with patch.object(cls,"apply",call):
                yield self.auto


def diff(x,y):
    assert x.shape==y.shape and x.dtype==y.dtype==torch.bfloat16
    return dict(elements=x.numel(),different=int((x.view(torch.int16)!=y.view(torch.int16)).sum()),
                max_abs=float((x.float()-y.float()).abs().max()))


def stages(bank,state,choices,tag):
    # Strictly untimed eager probes into the deterministic production path.
    sm=import_module("flashinfer.fused_moe.cute_dsl.sm90_fused_moe")
    cls=expert_cls()
    original=cls.apply
    sig=inspect.signature(original)
    fin=sm.sm90_contiguous_grouped_gemm_finalize_fusion
    reduce=sm.moe_unpermute
    got={}
    def record(*args,**kwargs):
        vals=sig.bind(*args,**kwargs).arguments
        got.update({k:vals[k] for k in ("hidden_states","w1","w2","topk_weights","topk_ids")})
        got["hidden_states"]=vals["hidden_states"].clone()
        got["topk_weights"]=vals["topk_weights"].clone()
        got["topk_ids"]=vals["topk_ids"].clone()
        result=original(*args,**kwargs)
        got["out"]=vals["output"].clone()
        return result
    def observe(*args,**kw):
        got["mid"]=args[0].clone()
        return fin(*args,**kw)
    def observe_reduce(*args,**kw):
        got["map"]=kw["expanded_idx_to_permuted_idx"].clone()
        got["down"]=kw["permuted_input"].clone()
        return reduce(*args,**kw)
    x=state["x"].cuda().contiguous()
    with bank.auto.context(8),patch.object(cls,"apply",record),patch.object(
            sm,"sm90_contiguous_grouped_gemm_finalize_fusion",observe),patch.object(
            sm,"moe_unpermute",observe_reduce):
        bank.auto.block(x)
    p=got["topk_weights"]
    ids=got["topk_ids"]
    reference=got["mid"].view(-1,512).index_select(0,got["map"].flatten().long())
    result={}
    for key,cfg in choices.items():
        rows,act,method,bk,ns=cfg
        mid=torch.empty_like(reference)
        down=x.new_empty((64,2048))
        final=torch.empty_like(got["out"])
        project(got["hidden_states"],got["w1"],mid,ids,False,rows,act,bk,ns)
        project(mid,got["w2"],down,ids,True)
        combine(down,p,ids,final,method)
        result[key]=dict(mid=diff(mid,reference),down=diff(down,got["down"].view_as(down)),
                         routed=diff(final,got["out"]))
    log("stages",case=tag,results=result)
    return result


def run():
    import vllm,flashinfer,triton
    source=load_cases(Path("/states"))
    deadline=float(os.environ["PHASE_DEADLINE"])
    log("start",device=torch.cuda.get_device_name(),versions=[str(m.__version__) for m in (torch,triton,vllm,flashinfer)],
        tiles=TILES,algorithm="minimize development output errors, break ties by mean normalized latency")
    seed=731291
    def evaluate(row,stage,specs,rounds):
        nonlocal seed
        seed+=1
        sample=load(row)
        occupancy(sample["ids"].tolist())
        data=bank.measure(sample["x"],specs,seed,rounds,expected=sample,full=True)
        log(stage,group=row["group"],split=row["split"],step=row["step"],sha256=row["sha256"],data=data)
        return data
    def audit(row,choices):
        try:
            return stages(bank,load(row),choices,
                [row["split"],row["group"],row["layer"],row["step"]])
        except Exception:
            log("stage_error",trace=traceback.format_exc())
            traceback.print_exc()
            return {}
    for layer in (19,0,39,9,29):
        if time.time()>deadline-20:
            log("partial",next_layer=layer)
            return
        dev=sorted([r for r in source if r["layer"]==layer and r["split"]=="dev" and r["group"]==0],
                   key=lambda r:r["step"])
        bank=Bank(Path("/weights/model"),layer,Path("out"))
        bank.warm(load(dev[0])["x"])
        log("factory",info=bank.info)
        print("layer",layer,"time left",round(deadline-time.time()),flush=True)
        if layer==19:
            choices={}
            for i,cfg in enumerate(TILES):
                name="f"+str(i)
                try:
                    d=evaluate(dev[0],"probe",{"A":("A",None),name:("A",cfg)},3)
                    if d["passed"]:
                        choices[name]=cfg
                except Exception:
                    log("unsupported",key=name,trace=traceback.format_exc())
                    traceback.print_exc()
            assert choices
            parts=audit(dev[0],choices)
            specs={"A":("A",None),"X":("A","old"),**{k:("A",v) for k,v in choices.items()}}
            fit=[evaluate(r,"dev",specs,17) for r in dev]
            scores={}
            for k in choices:
                ratios=[]
                errs=[]
                for d in fit:
                    if not d["checks"][k]["passed"]:
                        break
                    sm=d["timing"]["samples_us"]
                    ratios.append(median(sm[k+"/graph"]["event"])/median(sm["A/graph"]["event"]))
                    errs.append(d["checks"][k]["output"]["relative_l2"])
                if len(ratios)==len(fit):
                    scores[k]=(sum(v>0 for v in errs),mean(errs),
                        sum(v["different"] for v in parts.get(k,{}).values()),mean(ratios))
            winner=min(scores,key=scores.get)
            freeze=choices[winner]
            log("freeze",key=winner,config=freeze,scores=scores)
            print("winner",winner,freeze,flush=True)
            specs={"A":("A",None),"A2":("A",None),"X":("A","old"),"Y":("A",freeze)}
            for k in ("f0","f1","f2"):
                if k in scores and choices[k]!=freeze:
                    specs[k]=("A",choices[k])
        test=sorted([r for r in source if r["layer"]==layer and r["split"] in ("heldout","unseen")],
                    key=lambda r:(r["group"],r["step"],r["split"]))
        for i,row in enumerate(test):
            if time.time()>=deadline-3:
                log("partial",layer=layer)
                return
            if i in (0,4,12,19):
                audit(row,{"Y":freeze})
            evaluate(row,"test",specs,31)
        del bank
        gc.collect()
        torch.cuda.empty_cache()
    log("complete")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        run()
    if torch.distributed.is_initialized():
        from vllm.distributed import destroy_distributed_environment,destroy_model_parallel
        destroy_model_parallel()
        destroy_distributed_environment()

