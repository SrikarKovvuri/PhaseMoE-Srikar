"""One local HTTP-free AsyncLLM deployment with separate timing and scheduler probes."""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from cross_hardware_validation.benchmarks.serving.common import digest
from qwen35_validation.benchmarks.serving.client import numerical, stream
from qwen35_validation.benchmarks.serving.plan import plans
from qwen35_validation.integrations import bridge
from qwen35_validation.workloads.prepare import load_inputs, manifest

ARM = os.environ.get("T8_ARM")
TRACE = Path("traces") / str(ARM)


def log(kind, **fields):
    with open("samples.jsonl","a") as f:
        print(json.dumps(dict(arm=ARM, kind=kind, epoch=time.time(), **fields),allow_nan=False),file=f)


async def run(model):
    if ARM not in ("A","X","A2"):
        raise ValueError(ARM)
    inputs = load_inputs()
    rows = {r["id"]:r for r in inputs["unseen"]}
    trials = plans(inputs, "recheck")
    for cells in trials.values():
        cells.pop("decode_c4")
        cells["decode_c7"] = dict(cells["decode_c6"],concurrency=7)
    log("plan",workloads=digest(manifest(inputs)),trials=trials)
    t0 = time.time()
    if ARM=="X":
        bridge.EXTENSION = "t8_serving.hook.Worker"
    llm, opts = bridge.start_engine(model,"A",{},TRACE,capacity=16,
            length=2048,memory=0.945,batch_tokens=2048,capture_sizes=[1,2,4,6,8,16])
    try:
        cfg = llm.vllm_config
        print(ARM, "loaded",round(time.time()-t0,2),flush=True)
        async def control(key,n):
            task, bank = numerical(inputs["check"],n)
            result = await stream(llm,task,bank,key,check=True)
            if result["metrics"]["failures"]:
                raise RuntimeError("incomplete control")
            return result
        for i in range(2):
            await control("warm"+str(i),8)
        status = (await llm.collective_rpc("phasemoe_status"))[0]
        log("ready", startup=time.time()-t0, status=status, options=opts,
            graph=str(cfg.compilation_config.cudagraph_mode),
            sizes=cfg.compilation_config.cudagraph_capture_sizes)
        if len(status["backends"])!=40 or set(status["backends"].values())!={"FlashInferCuteDSLSm90Experts"}:
            raise RuntimeError("Automatic CuTeDSL required in all layers")
        if ARM=="X" and set(status["capture_layers"])!=set(range(40)):
            raise RuntimeError(f"Missing captured layers. {status.get('dispatch_sample')}")
        # Retain divergence diagnostics. Speed measurements remain exploratory
        # until numerical equivalence or an agreed quality margin is established.
        for i in range(2):
            log("quality",rep=i,sample=await control("locked"+str(i),128))

        async def collect(kind,c,r):
            if bridge.remaining()<7:
                raise TimeoutError("Budget stop")
            task = trials[str(r)]["decode_c"+str(c)]
            tag = f"{kind}_c{c}_r{r}"
            result = await stream(llm, task, rows,tag)
            log(kind,rep=r,concurrency=c,sample=result)
            if result["metrics"]["failures"]:
                raise ValueError(tag)
            print(ARM,tag,round(result["metrics"]["tok_s"],2),flush=True)
        # Prime GDN and continuous refill before any trial. C8 is the primary endpoint.
        for c in (8,6,7):
            await collect("prime",c,0)
        for r in range(5):
            for c in ((8,6,7) if r%2==0 else (7,6,8)):
                await collect("timing",c,r)
        for r in (0,2,4):
            await collect("repeat",8,r)
        # Hook scheduler only after timing. Keep full prompt and completion lengths.
        for c in (8,6,7):
            tag = "c"+str(c)
            await llm.collective_rpc("phasemoe_mark",args=(tag,))
            try:
                await collect("replay",c,0)
            finally:
                await llm.collective_rpc("phasemoe_mark",args=(None,))
        log("complete",status=(await llm.collective_rpc("phasemoe_status"))[0],
            seconds=time.time()-t0)
    finally:
        llm.shutdown(timeout=10)


if __name__=="__main__":
    asyncio.run(run(Path(sys.argv[1])))

