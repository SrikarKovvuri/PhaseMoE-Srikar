"""Profile three fixed, pretrained Qwen3.5-35B-A3B layer-zero T8 inputs."""
from contextlib import contextmanager
from importlib import import_module
import json
import time
from pathlib import Path
import random
import sys
import traceback
from unittest.mock import patch

import torch
from t8_parity import fused
from t8_parity.blocks import Bank, load, load_cases, engine
from t8_nsight.direct import _direct
from vllm_main_integration.benchmarks.timing import Timed, paired

HERE = Path(__file__).parent
OUT = Path("out")
MODE = sys.argv[1] if __name__ == "__main__" else "test"
CFG = tuple(json.loads((HERE.parent/"t8_parity/selection.json").read_text())["config"])
CASES = [(62,3,16),(54,0,64),(19,2,1)]
ARMS = ("A","Y","D","C","M","B","A2","G")


def record(kind, **kw):
    with (OUT/(MODE+".jsonl")).open("a") as f:
        print(json.dumps(dict(kind=kind,**kw),allow_nan=False),file=f)


@contextmanager
def using(bank, arm, keep):
    # Reproduce the actual selected A tactic archived in all five original layers.
    # A fresh autotune is kept separately as G because the selected tactic varies.
    if arm in ("G","Y","D"):
        with configured(bank,"A" if arm=="G" else arm,keep) as m:
            yield m
        return
    from flashinfer.autotuner import AutoTuner
    original = AutoTuner.choose_one
    def selected(self,custom_op,*args,**kwargs):
        runner,tactic=original(self,custom_op,*args,**kwargs)
        if "run_moe_sm90" in str(custom_op):
            keep["selected"] = True
            return runner,(64, ((64,64),1), ((64,128),(1,1),False))
        return runner,tactic
    with patch.object(AutoTuner,"choose_one",selected), configured(bank,arm,keep) as m:
        yield m
        assert keep.get("selected")


@contextmanager
def configured(bank, arm, keep):
    """M/B cache one fixed map for one input only. Never a live serving path."""
    if arm in ("A","A2","Y","D"):
        with bank.using(("A",CFG if arm in ("Y","D") else None),8) as model:
            if arm=="D":
                with patch.object(fused,"_expert",_direct):
                    yield model
            else:
                yield model
        return
    assert arm in ("M","C","B")
    sm = import_module("flashinfer.fused_moe.cute_dsl.sm90_fused_moe")
    native, reduce = sm.moe_sort, sm.moe_unpermute
    state = {}
    def sort(*args,**kw):
        state["ids"] = kw["token_selected_experts"]
        if arm=="C":
            return native(*args,**kw)
        if "maps" not in keep:
            keep["maps"] = native(*args,**kw)
        return keep["maps"]
    def combine(*args,**kw):
        if arm=="M":
            return reduce(*args,**kw)
        assert kw["input_is_expanded"] and not args
        state["custom"] = True
        fused.combine(kw["permuted_input"],kw["topk_scales"],state["ids"],kw["output"],"fma")
    with bank.using(("A",None),8) as model, patch.object(sm,"moe_sort",sort), patch.object(sm,"moe_unpermute",combine):
        yield model
        assert "ids" in state and (arm=="M" or state["custom"])


def bits(x,y):
    return x.shape==y.shape and x.dtype==y.dtype==torch.bfloat16 and torch.equal(
        x.view(torch.int16),y.view(torch.int16))


def check(bank, row, active):
    sample=load(row)
    x=sample["x"].cuda().contiguous()
    with bank.using(("A",None),8) as m:
        obs=engine.observed(m,x,None,None)
        ids=obs["ids"].int().contiguous()
        p=obs["weights"].float().contiguous()
        ref=m.execute(x,ids,p).clone()
    assert torch.isfinite(ref).all() and torch.isfinite(obs["y"]).all()
    assert ids.unique().numel()==active and ids.shape==(8,8)
    assert torch.equal(ids,sample["ids"].cuda()) and torch.equal(p,sample["weights"].cuda())
    assert torch.equal(obs["y"],sample["y"].cuda())
    record("case",name=str(active),layer=row["layer"],group=row["group"],step=row["step"],
           split=row["split"],sha256=row["sha256"],ids=ids.tolist(),
           x_sha256=engine.fingerprint(x),ids_sha256=engine.fingerprint(ids),
           weights_sha256=engine.fingerprint(p),shape=list(x.shape))
    return x, ids,p, ref,obs["y"]


def graphs(bank,cases):
    all_jobs, keep = {}, []
    for active, (x,ids,p,ref,y) in cases.items():
        for mode in ("full","routed"):
            args, expected = ((x,None,None),y) if mode=="full" else ((x,ids,p),ref)
            runs = {}
            for arm in ARMS:
                if MODE=="systems" and arm=="A2":
                    continue
                cache = {}
                keep.append(cache)
                try:
                    with using(bank,arm,cache) as m:
                        job=Timed(lambda m=m,a=args:m.execute(*a))
                    job.graph.replay()
                    assert bits(job.output,expected), "BF16 mismatch"
                    runs[arm]=job
                except Exception:
                    record("skipped",active=active,mode=mode,arm=arm,error=traceback.format_exc())
                    if arm in ("A","Y"):
                        raise
            record("graphs",active=active,mode=mode,exact=list(runs))
            if MODE=="events":
                stats=paired(runs,92000+active,71,eager=False)
                for job in runs.values():
                    assert bits(job.output,expected)
                record("timing",active=active,mode=mode,stats=stats)
            all_jobs[active,mode]=runs
    return all_jobs,keep


def timeline(groups):
    rng=random.Random(38218)
    tags=[]
    for runs in groups.values():
        for job in runs.values():
            for _ in range(5):
                job.graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    # Give the profiler time to synchronize clocks outside measured NVTX windows.
    scratch=torch.zeros(1024,device="cuda")
    for _ in range(10):
        scratch.add_(1)
        torch.cuda.synchronize()
        time.sleep(.12)
    for i in range(17):
        order=list(groups)
        rng.shuffle(order)
        for active,mode in order:
            runs=groups[active,mode]
            names=list(runs)
            rng.shuffle(names)
            for arm in names:
                tag=f"PM_{mode}_{active}_{arm}_{i:02}"
                tags.append(tag)
                torch.cuda.nvtx.range_push(tag)
                runs[arm].graph.replay()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
    for _ in range(10):
        scratch.add_(1)
        torch.cuda.synchronize()
        time.sleep(.12)
    torch.cuda.cudart().cudaProfilerStop()
    record("windows",tags=tags)


def counters(bank,cases):
    # Restrict Compute to ordered routes through the combined output.
    # Full-model and block timing are separate from this serializing pass.
    for active,(x,ids,p,ref,y) in cases.items():
        for arm in ("A","Y","D"):
            with using(bank,arm,{}) as m:
                for _ in range(4):
                    out=m.execute(x,ids,p)
                assert bits(out,ref)
                torch.cuda.synchronize()
                tag=f"PM_routed_{active}_{arm}"
                record("target",tag=tag)
                torch.cuda.cudart().cudaProfilerStart()
                torch.cuda.nvtx.range_push(tag)
                out=m.execute(x,ids,p)
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                torch.cuda.cudart().cudaProfilerStop()
                assert bits(out,ref)
                record("verified",tag=tag)


def run():
    import flashinfer, triton, vllm
    versions=[str(m.__version__) for m in (torch,triton,vllm,flashinfer)]
    rows=load_cases(Path("/states"))
    def row(split,g,t):
        found,=[r for r in rows if (r["split"],r["group"],r["layer"],r["step"])==(split,g,0,t)]
        return found
    bank=Bank(Path("/weights/model"),0,OUT)
    bank.warm(load(row("dev",0,1))["x"])
    assert bank.auto.info["compute"]=="FlashInferCuteDSLSm90Experts"
    record("setup",pinned_A=[64,[[64,64],1],[[64,128],[1,1],False]],versions=versions,config=CFG,device=torch.cuda.get_device_name(),factory=bank.info)
    cases={k:check(bank,row("heldout",g,t),k) for k,g,t in CASES}
    if MODE=="compute":
        counters(bank,cases)
    else:
        groups,keep=graphs(bank,cases)
        if MODE=="systems":
            timeline(groups)
        if MODE in ("fallback","ranges"):
            from torch.profiler import profile,ProfilerActivity
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
                for i in range(9):
                    for (active,mode),runs in groups.items():
                        for arm,job in runs.items():
                            with torch.profiler.record_function(f"PM_{mode}_{active}_{arm}_{i:02}"):
                                torch.cuda.nvtx.range_push(f"PM_{mode}_{active}_{arm}_{i:02}")
                                job.graph.replay()
                                torch.cuda.synchronize()
                                torch.cuda.nvtx.range_pop()
            prof.export_chrome_trace(str(OUT/"cup.json"))
    record("complete")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        run()
    if torch.distributed.is_initialized():
        from vllm.distributed import destroy_distributed_environment,destroy_model_parallel
        destroy_model_parallel()
        destroy_distributed_environment()
