"""Time-bounded, single-use validation on one H100 per stage. No deployment."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile

import modal

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from cross_hardware_validation.modal.launch import runtime
from qwen35_validation.modal.launch import archive

LIMIT=18.0
WINDOW={"blocks":310,"serve":955,"repeat":760}
OUT=Path(os.environ.get("PARITY_OUT",HERE/"results"))
LEDGER=OUT/"reservations.json"


def pack(path,stage,inputs=None):
    archive(path)
    with zipfile.ZipFile(path,"a",compression=zipfile.ZIP_DEFLATED) as z:
        for src in ("t8_dispatch/kernel.py","t8_serving/packed.py","t8_serving/validate.py",
                    "t8_serving/hook.py","t8_parity/fused.py","t8_parity/blocks.py"):
            z.write(ROOT/src,src)
        if stage!="blocks":
            for f in ("worker.py","service.py","gsm.py","gsm_manifest.json","forced.py"):
                z.write(HERE/f,"t8_parity/"+f)
            with zipfile.ZipFile(ROOT/"t8_serving/results/paired/serving.zip") as old:
                calls=[json.loads(l) for l in old.read("samples.jsonl").splitlines()]
                ref=next(r["sample"] for r in calls if r["arm"]=="A" and r["kind"]=="quality" and r["rep"]==0)
            z.writestr("t8_parity/continuation.json",json.dumps(ref))
            z.write(inputs,"t8_parity/gsm_inputs.json")
            z.write(HERE/"selection.json","t8_parity/selection.json")


def make(stage):
    def worker(deadline):
        import io,json,os,shutil,signal,subprocess,sys,tempfile,time,zipfile
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with zipfile.ZipFile("/opt/parity.zip") as z:
                z.extractall(root)
            cache="/compile/h100"
            def gpu():
                return subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu","--format=csv,noheader"],text=True).strip()
            name=gpu()
            if "H100" not in name or "\n" in name:
                raise ValueError(name)
            report=dict(device=name,start=time.time(),stage=stage,engines=[])
            env=dict(os.environ,PYTHONPATH=tmp,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                XDG_CACHE_HOME=cache,VLLM_CACHE_ROOT=cache+"/vllm",TRITON_CACHE_DIR=cache+"/triton",
                TORCHINDUCTOR_CACHE_DIR=cache+"/inductor",FLASHINFER_WORKSPACE_BASE=cache+"/flashinfer",
                CUDA_CACHE_PATH=cache+"/cuda",PHASE_DEADLINE=str(int(deadline-18)),
                LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:"+os.environ.get("LIBRARY_PATH",""),
                QWEN_LOAD_THREADS="4")
            def run(arm,module,*args):
                start=time.time()
                print("launch",arm,round(deadline-start),"s left",flush=True)
                with (root/"run.log").open("ab") as log:
                    proc=subprocess.Popen([sys.executable,"-u","-m","t8_parity."+module,*args],
                        cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                        env=dict(env,T8_ARM=arm,PARITY_STAGE=stage))
                    try:
                        result=proc.wait(timeout=max(1,deadline-time.time()-12))
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL)
                        proc.wait()
                        result=124
                print("exit",arm,result,round(deadline-time.time()),"s left",flush=True)
                report["engines"].append(dict(arm=arm,exit=result,seconds=time.time()-start,gpu=gpu()))
                return result
            print(name,flush=True)
            if stage=="blocks":
                code=run("projections","blocks")
            else:
                model=Path("/tmp/qwen-model")
                model.mkdir()
                files=[s for s in Path("/weights/model").iterdir() if s.is_file()]
                with ThreadPoolExecutor(7) as pool:
                    list(pool.map(lambda p:shutil.copyfile(p,model/p.name),files))
                report["stage_s"]=time.time()-report["start"]
                for arm in (("A","Y","X") if stage=="serve" else ("Y","A")):
                    if deadline-time.time()<50:
                        code=124
                        break
                    code=run(arm,"service",str(model))
                    if code:
                        break
            result=io.BytesIO()
            report.update(code=code,finish=time.time())
            with zipfile.ZipFile(result,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
                for p in [root/"run.log",root/"raw.jsonl",*(root/"traces").rglob("*.json*")]:
                    if p.is_file():
                        z.write(p,p.relative_to(root).as_posix())
                z.writestr("status.json",json.dumps(report))
            if code:
                print((root/"run.log").read_text(errors="replace")[-1400:])
            return code,result.getvalue()
    return worker


def launch(stage,path):
    seconds=WINDOW[stage]
    ws=modal.Workspace.from_context()
    rates={k:float(v) for k,v in dict(ws.billing.rates()).items()}
    usd=float(ws.billing.summary().metered_cost)
    rate=rates["gpu_hour_cost_h100"]+8*rates["cpu_hour_cost"]+48*rates["mem_gib_hour_cost"]
    reserve=rate*(seconds+85)/3600
    prior=json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    if any(a["status"]=="open" for a in prior):
        raise RuntimeError("Review open reservation before launch")
    before=max(usd,14.56+sum(a["estimate"] for a in prior))
    print("metered",usd,"accounting floor",before,"reservation",reserve,flush=True)
    if before+reserve+0.15>LIMIT:
        raise RuntimeError("Cap exceeded")
    dest=OUT/(stage+".zip")
    if dest.exists():
        raise FileExistsError(dest)
    app=modal.App("phasemoe-parity-"+stage,include_source=False)
    volumes={"/weights":modal.Volume.from_name("phasemoe-3-qwen-2508b24-weights").read_only(),
             "/compile":modal.Volume.from_name("phasemoe-2-349acd6-compile")}
    if stage=="blocks":
        volumes["/states"]=modal.Volume.from_name("phasemoe-3-qwen-2508b24-states").read_only()
    f=app.function(name="validate",serialized=True,image=runtime().add_local_file(path,"/opt/parity.zip"),
        volumes=volumes,gpu="H100!",cpu=(2,8),memory=(8192,49152),max_containers=1,
        scaledown_window=2,single_use_containers=True,retries=0,timeout=seconds,startup_timeout=70)(make(stage))
    row=dict(stage=stage,status="open",before=usd,cap=LIMIT,maximum_rate_per_hour=rate,seconds_limit=seconds,
             reservation=reserve,package_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    def save():
        LEDGER.write_text(json.dumps(prior,indent=2)+"\n")
    prior.append(row)
    save()
    start=None
    try:
        with modal.enable_output(),app.run():
            start=time.time()
            call=f.spawn(start+seconds)
            row["call_id"]=call.object_id
            save()
            try:
                code,blob=call.get(timeout=seconds+10)
            except BaseException:
                call.cancel(terminate_containers=True)
                raise
            dest.write_bytes(blob)
            row.update(status="complete" if code==0 else "failed",exit=code)
            if code:
                raise RuntimeError("See saved archive for exit "+str(code))
    finally:
        elapsed=time.time()-start if start else 0
        row.update(elapsed=elapsed,estimate=rate*min(elapsed+60,seconds+85)/3600)
        save()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=list(WINDOW))
    p.add_argument("--run",action="store_true")
    p.add_argument("--inputs",type=Path,default=ROOT.parent/"tmp"/"t8_gsm"/"gsm_inputs.json")
    args=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as d:
        z=Path(d)/"parity.zip"
        pack(z,args.stage,args.inputs)
        if args.run:
            launch(args.stage,z)


