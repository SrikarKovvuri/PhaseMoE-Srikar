"""Bounded Qwen T8 replay using existing volumes. No deployment or new weight downloads."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

import modal

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from cross_hardware_validation.modal.launch import runtime

LIMIT=15.
WINDOW=320
OUT=Path(os.environ.get("T8_OUT",HERE/"results"))
OUT.mkdir(exist_ok=True,parents=True)
LEDGER=OUT/"checks.json"
from qwen35_validation.modal.launch import archive as qwen_archive

def pack(p,gpu,source,repeat,resume):
    qwen_archive(p)
    paths=["t8_dispatch/real.py","t8_dispatch/kernel.py"]
    paths.extend("execution_study/prior_art/"+f for f in ["LICENSE-SGLANG","sglang_pair.py","sglang_prior.py","sglang_single.cu"])
    with zipfile.ZipFile(p,"a",compression=zipfile.ZIP_DEFLATED) as z:
        for x in paths:z.write(ROOT/x,x)
        if repeat:
            data=(OUT/"h100.jsonl.gz").read_bytes()
            rows=[json.loads(line) for line in gzip.decompress(data).splitlines()]
            assert gpu=="h100" and rows[-1]["kind"]=="complete"
            freeze,=[r for r in rows if r["kind"]=="freeze"]
            assert all(r["data"]["passed"] for r in rows if r["kind"]=="test")
            payload={"sha256":hashlib.sha256(data).hexdigest(),"choices":freeze["choices"],"tiles":freeze["tiles"]}
            z.writestr("t8_dispatch/frozen.json",json.dumps(payload))
        if resume:
            from statistics import mean,median
            data=(OUT/"l40s_local_reference.jsonl.gz").read_bytes()
            dev=[json.loads(line) for line in gzip.decompress(data).splitlines()]
            dev=[r for r in dev if r["kind"]=="tune"]
            assert all(r["data"]["passed"] and r["split"]=="dev" for r in dev)
            tiles=[]
            scores={}
            for i in sorted({r["tile_index"] for r in dev}):
                rows=[r["data"] for r in dev if r["tile_index"]==i]
                if len(rows)!=3: continue
                assert len(tiles)==i
                tiles.append(rows[0]["dispatch"]["B"]["tile"])
                for key in rows[0]["specs"]:
                    if key in ("A","N"): continue
                    def cost(row,arm):
                        return median(row["timing"]["samples_us"][arm+"/graph"]["event"])
                    scores.setdefault(key,[]).append((mean(cost(r,key)/cost(r,"N") for r in rows),i))
            assert len(tiles)>=7
            choices={k:tiles[min(v)[1]] for k,v in scores.items()}
            payload={"sha256":hashlib.sha256(data).hexdigest(),"choices":choices,"tiles":tiles,"scores":scores}
            z.writestr("t8_dispatch/resume.json",json.dumps(payload))
        if gpu=="l40s":
            from t8_dispatch.port import pack as methods
            z.write(HERE/"port.py","t8_dispatch/port.py")
            methods(z,source)


def build(gpu,same_device):
    def worker(deadline):
        import gzip,os,time,zipfile,tempfile,subprocess,sys
        with tempfile.TemporaryDirectory() as work:
            with zipfile.ZipFile("/opt/study.zip") as z:z.extractall(work)
            name=subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).strip()
            if gpu.upper() not in name or "\n" in name:raise ValueError(name)
            print(name,flush=True)
            cache="/compile/"+gpu
            env=dict(os.environ,PYTHONPATH=work,OMP_NUM_THREADS="1",HF_HUB_OFFLINE="1",
                     T8_DEVICE_REFERENCE="1" if same_device else "0",
                     TRANSFORMERS_OFFLINE="1",XDG_CACHE_HOME=cache,VLLM_CACHE_ROOT=cache+"/vllm",
                     TRITON_CACHE_DIR=cache+"/triton",TORCHINDUCTOR_CACHE_DIR=cache+"/inductor",
                     FLASHINFER_WORKSPACE_BASE=cache+"/flashinfer",CUDA_CACHE_PATH=cache+"/cuda",
                     PHASE_DEADLINE=str(int(deadline-17)))
            env["LIBRARY_PATH"]="/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:"+env.get("LIBRARY_PATH","")
            env["LD_LIBRARY_PATH"]="/usr/local/cuda/lib64:"+env.get("LD_LIBRARY_PATH","")
            args=[sys.executable,"-u","-m","t8_dispatch.real"]
            try:
                result=subprocess.run(args,cwd=work,env=env,timeout=max(1,deadline-time.time()-8),
                                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                code,log=result.returncode,result.stdout
            except subprocess.TimeoutExpired as e:
                code,log=124,(e.stdout or b"")+b"\nTimeout"
            path=work+"/raw.jsonl"
            raw=open(path,"rb").read() if os.path.exists(path) else b""
            return code,log.decode(errors="replace"),gzip.compress(raw)
    return worker

def launch(gpu,name,archive):
    w=modal.Workspace.from_context()
    rates={k:float(v) for k,v in dict(w.billing.rates()).items()}
    usd=float(w.billing.summary().metered_cost)
    hourly=rates["gpu_hour_cost_"+gpu]+6*rates["cpu_hour_cost"]+48*rates["mem_gib_hour_cost"]
    prior=json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    if any(r["status"]=="open" for r in prior):
        raise RuntimeError("Prior reservation remains open")
    cost=sum(r["estimate_upper"] for r in prior)
    reserve=hourly*(WINDOW+90)/3600
    if cost+reserve>1.19 or max(usd,13.293+cost)+reserve+.55>LIMIT:
        raise RuntimeError(("reservation refused",usd,cost,reserve))
    dest=OUT/(name+".jsonl.gz")
    if dest.exists():raise FileExistsError(dest)
    volumes={"/weights":modal.Volume.from_name("phasemoe-3-qwen-2508b24-weights").read_only(),
             "/states":modal.Volume.from_name("phasemoe-3-qwen-2508b24-states").read_only(),
             "/compile":modal.Volume.from_name("phasemoe-2-349acd6-compile")}
    app=modal.App("phasemoe-t8-"+gpu,include_source=False)
    f=app.function(name="paired",image=runtime().add_local_file(archive,"/opt/study.zip"),
          serialized=True,gpu="H100!" if gpu=="h100" else "L40S",volumes=volumes,memory=(8192,49152),
          cpu=(2,6),timeout=WINDOW,startup_timeout=60,max_containers=1,scaledown_window=2,
          single_use_containers=True,retries=0)(build(gpu,name in ("l40s_local_reference","l40s_frozen")))
    row=dict(device=gpu,package_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),stage=name,utc=int(time.time()),before_metered=usd,hourly_upper=hourly,
             reservation=reserve,status="open",limit_seconds=WINDOW)
    prior.append(row)
    def save(): LEDGER.write_text(json.dumps(prior,indent=2)+"\n")
    save()
    started=None
    try:
        with modal.enable_output(),app.run():
            started=time.time()
            call=f.spawn(started+WINDOW)
            try:
                code,log,raw=call.get(timeout=WINDOW+8)
            except BaseException:
                call.cancel(terminate_containers=True)
                raise
            dest.write_bytes(raw)
            (OUT/(name+".log")).write_text(log,encoding="utf8")
            print(log[-1700:])
            if code!=0:raise RuntimeError("remote exit "+str(code))
            row["status"]="complete"
    finally:
        elapsed=0 if started is None else time.time()-started
        row.update(seconds=elapsed,estimate_upper=hourly*(elapsed+60)/3600)
        if row["status"]=="open":row["status"]="failed"
        save()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--gpu",choices=["h100","l40s"],default="h100")
    parser.add_argument("--source",type=Path,default=ROOT.parent/"tmp"/"vllm_t8_current")
    parser.add_argument("--pack-only",action="store_true")
    parser.add_argument("--repeat",action="store_true")
    parser.add_argument("--device-reference",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.resume:
        if args.gpu!="l40s" or args.repeat or args.device_reference: parser.error("--resume requires --gpu l40s")
        WINDOW=255
    if args.device_reference:
        if args.gpu!="l40s" or args.repeat: parser.error("--device-reference requires --gpu l40s")
        WINDOW=190
    if args.repeat:
        WINDOW=200
    sys.stdout.reconfigure(encoding="utf8")
    sys.stderr.reconfigure(encoding="utf8")
    with tempfile.TemporaryDirectory() as d:
        archive=Path(d)/"study.zip"
        pack(archive,args.gpu,args.source,args.repeat,args.resume)
        if not args.pack_only:
            launch(args.gpu,args.gpu+("_repeat" if args.repeat else "_frozen" if args.resume else "_local_reference" if args.device_reference else ""),archive)

