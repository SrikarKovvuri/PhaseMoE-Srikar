"""One ephemeral H100, one budget reservation, two warm vLLM deployments."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from qwen35_validation.modal.launch import archive
from cross_hardware_validation.modal.launch import runtime

WINDOW = 530
LIMIT = 15.0
OUT = Path(os.environ.get("T8_SERVING_OUT",HERE/"results"/"paired"))


def pack(path):
    archive(path)
    with zipfile.ZipFile(path,"a",compression=zipfile.ZIP_DEFLATED) as z:
        for f in ("packed.py","validate.py","serve.py","hook.py"):
            z.write(HERE/f,"t8_serving/"+f)
        z.write(HERE.parent/"t8_dispatch"/"kernel.py","t8_dispatch/kernel.py")
        assert "qwen35_validation/integrations/runtime.py" in z.namelist()


def worker(deadline):
    import os, io, time, shutil, signal, subprocess, sys, tempfile, zipfile, json
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with zipfile.ZipFile("/opt/serve.zip") as z:
            z.extractall(root)
        name = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,power.limit",
            "--format=csv,noheader"],text=True).strip()
        if "H100" not in name or "\n" in name:
            raise ValueError(name)
        log = root/"run.log"
        cache = "/compile/h100"
        env = dict(os.environ,PYTHONPATH=tmp,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
            XDG_CACHE_HOME=cache,VLLM_CACHE_ROOT=cache+"/vllm",TRITON_CACHE_DIR=cache+"/triton",
            TORCHINDUCTOR_CACHE_DIR=cache+"/inductor",FLASHINFER_WORKSPACE_BASE=cache+"/flashinfer",
            CUDA_CACHE_PATH=cache+"/cuda",PHASE_DEADLINE=str(int(deadline-17)),
            LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:"+os.environ.get("LIBRARY_PATH",""),
            QWEN_LOAD_THREADS="4")
        def run(arm, module, *args):
            print("launch",arm,round(deadline-time.time()),"s left",flush=True)
            with log.open("ab") as f:
                proc = subprocess.Popen([sys.executable,"-u","-m",module,*args],
                    cwd=root,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
                    env=dict(env,T8_ARM=arm))
                try:
                    rc = proc.wait(timeout=max(1,deadline-time.time()-11))
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
                    rc=124
            print("exit",arm,rc,round(deadline-time.time()),"s left",flush=True)
            return rc
        print(name,flush=True)
        model = Path("/tmp/qwen-model")
        model.mkdir()
        started = time.time()
        # Stage once, reusing exactly the same local weights and caches across arms.
        files = [p for p in Path("/weights/model").iterdir() if p.is_file()]
        with ThreadPoolExecutor(7) as pool:
            stage = [pool.submit(shutil.copyfile,p,model/p.name) for p in files]
            code = run("check","t8_serving.validate","--vllm")
            for job in stage:
                job.result()
        staging = time.time()-started
        print("weights and checks",len(files),round(staging,2),"s",flush=True)
        if not code:
            for arm in ("X","A"):
                if deadline-time.time()<45:
                    code=124
                    break
                code = run(arm,"t8_serving.serve",str(model))
                if code:
                    break
        payload = io.BytesIO()
        with zipfile.ZipFile(payload,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for p in [log,root/"samples.jsonl",*(root/"traces").rglob("*.json*")]:
                if p.is_file():
                    z.write(p,p.relative_to(root).as_posix())
            z.writestr("status.json",json.dumps(dict(code=code,device=name,staging=staging,
                elapsed=time.time()-started)))
        if code:
            print(log.read_text(errors="replace")[-1600:],flush=True)
        return code,payload.getvalue()


def launch(path):
    ws = modal.Workspace.from_context()
    rates = {k:float(v) for k,v in dict(ws.billing.rates()).items()}
    usd = float(ws.billing.summary().metered_cost)
    rate = rates["gpu_hour_cost_h100"]+8*rates["cpu_hour_cost"]+48*rates["mem_gib_hour_cost"]
    # Include startup and scaledown time even though the worker deadline includes startup.
    reserve = rate*(WINDOW+85)/3600
    print("Metered", usd, "reservation", reserve,flush=True)
    # Include a conservative allowance for the failed import preflight.
    if max(14.04,usd)+reserve+0.08>LIMIT:
        raise RuntimeError("Cumulative cap would be exceeded")
    OUT.mkdir(exist_ok=True,parents=True)
    ledger = OUT/"reservation.json"
    dest = OUT/"serving.zip"
    if ledger.exists() or dest.exists():
        raise FileExistsError("Refusing to overwrite a reservation")
    app = modal.App("phasemoe-packed-t8-serving",include_source=False)
    run = app.function(name="serve",serialized=True,image=runtime().add_local_file(path,"/opt/serve.zip"),
        volumes={"/weights":modal.Volume.from_name("phasemoe-3-qwen-2508b24-weights").read_only(),
                 "/compile":modal.Volume.from_name("phasemoe-2-349acd6-compile")},
        gpu="H100!",cpu=(2,8),memory=(8192,49152),max_containers=1,scaledown_window=2,
        single_use_containers=True,timeout=WINDOW,startup_timeout=70,retries=0)(worker)
    record = dict(status="reserved",before=usd,cap=LIMIT,maximum_rate_per_hour=rate,seconds_limit=WINDOW,
        reservation=reserve, package_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    def save():
        ledger.write_text(json.dumps(record,indent=2)+"\n")
    save()
    started = None
    try:
        with modal.enable_output(),app.run():
            started = time.time()
            call=run.spawn(started+WINDOW)
            try:
                code,blob=call.get(timeout=WINDOW+10)
            except BaseException:
                call.cancel(terminate_containers=True)
                raise
            dest.write_bytes(blob)
            record["status"]="complete" if code==0 else "failed"
            record["exit"]=code
            if code:
                raise RuntimeError(f"Serving returned {code}. Raw evidence saved.")
    finally:
        record["elapsed_seconds"]=time.time()-started if started else 0
        save()


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"serve.zip"
        pack(p)
        if sys.argv[1:]==["--run"]:
            launch(p)
        elif sys.argv[1:]!=["--pack-only"]:
            raise SystemExit("Use --pack-only or --run")

