"""One non-deployed H100 for matched event, Systems and Compute passes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import zipfile

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from t8_parity.cloud import pack, runtime

OUT = HERE/".private"  # Raw profiler reports can include the process environment.
CAP = 18.
INSTALL = ("if ! command -v nsys >/dev/null && [ ! -x /usr/local/cuda/bin/nsys ]; then "
           "apt-get update && (apt-get install -y --no-install-recommends cuda-nsight-systems-13-2 "
           "|| apt-get install -y --no-install-recommends nsight-systems-cli); fi "
           "&& /usr/local/cuda/bin/ncu --version && (command -v nsys || test -x /usr/local/cuda/bin/nsys)")


# Keep the application CUDA toolkit unchanged. Install only the profiler packages.
EXTRA = ("apt-get update && for kind in systems compute; do "
         "pkg=$(apt-cache pkgnames | grep -E \"^nsight-${kind}-20[0-9]{2}\\.[0-9]+(\\.[0-9]+)?$\" "
         "| grep -v '2026.1' | sort -V | tail -1); echo \"$pkg\"; "
         "if [ -n \"$pkg\" ]; then apt-get install -y --no-install-recommends \"$pkg\" || true; fi; done")


def profile(deadline, modes):
    requested=list(modes)
    import io, json, os, shutil, signal, subprocess, sys, tempfile, time, zipfile
    from pathlib import Path

    root=Path(tempfile.mkdtemp())
    with zipfile.ZipFile("/opt/pm.zip") as z:
        z.extractall(root)
    dest=root/"out"
    dest.mkdir()
    cache="/compile/h100"
    env=dict(os.environ,PYTHONPATH=str(root)+":"+os.getenv("PYTHONPATH",""),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        XDG_CACHE_HOME=cache,VLLM_CACHE_ROOT=cache+"/vllm",TRITON_CACHE_DIR=cache+"/triton",
        TORCHINDUCTOR_CACHE_DIR=cache+"/inductor",FLASHINFER_WORKSPACE_BASE=cache+"/flashinfer",
        CUDA_CACHE_PATH=cache+"/cuda",PHASE_DEADLINE=str(int(deadline-25)),
        LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:"+os.environ.get("LIBRARY_PATH",""))
    nsys=shutil.which("nsys") or "/usr/local/cuda/bin/nsys"
    ncu=shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    def gpu():
        return subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu","--format=csv,noheader"],text=True).strip()
    meta=dict(device=gpu(),calls=[],start=time.time())
    assert "H100" in meta["device"]
    print(meta["device"],flush=True)
    def command(step,args,limit,output=None):
        start=time.time()
        left=min(limit,deadline-start-(7 if requested==['compute'] else 20))
        if left<3:
            return 124
        print("start",step,round(left),"s available",flush=True)
        log=dest/(output or step+".log")
        with log.open("w") as f:
            p=subprocess.Popen(args,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                code=p.wait(timeout=left)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
                code=124
        meta["calls"].append(dict(step=step,args=args,code=code,seconds=time.time()-start,gpu=gpu()))
        print("exit",step,code,round(deadline-time.time()),"s remaining",flush=True)
        if code:
            print(log.read_text(errors="replace")[-1100:],flush=True)
        return code
    target=[sys.executable,"-u","-m","t8_nsight.target"]
    if modes==["compute"]:
        # Reproduce the working Phase 2 permission probe in the pristine CUDA image.
        # Use the same loader and GPU for both the probe and the actual capture.
        import glob
        ncu=env.get("PHASE_NCU","/usr/local/cuda/bin/ncu")
        meta["profiler"]=os.path.realpath(ncu)
        meta["requested_driver_caps"]=env.get("NVIDIA_DRIVER_CAPABILITIES")
        command("tools_compute",[ncu,"--version"],8)
        probe=[ncu,"--clock-control","none","--cache-control","none","--csv",
               "--metrics","dram__bytes_read.sum","--launch-count","1",sys.executable,
               "-c","import torch; torch.ones(1024,device='cuda'); torch.cuda.synchronize()"]
        def can_collect(step):
            code=command(step,probe,14)
            if code:
                return False
            import csv
            with (dest/(step+".log")).open(errors="replace") as f:
                for row in csv.reader(f):
                    if "dram__bytes_read.sum" in row and "byte" in row:
                        try:
                            return float(row[-1].replace(",",""))>=0
                        except ValueError:
                            continue
            return False
        if not can_collect("permission"):
            check_device = r"""
#include <cuda.h>
#include <cupti_profiler_target.h>
#include <cstdio>
int main(){
    int driver=0;
    auto cu=cuInit(0);
    cuDriverGetVersion(&driver);
    printf("cuInit=%d driver=%d\n", int(cu), driver);
    CUpti_Profiler_Initialize_Params init={CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    auto init_status=cuptiProfilerInitialize(&init);
    const char *detail=nullptr;
    cuptiGetResultString(init_status, &detail);
    printf("cuptiProfilerInitialize=%d %s\n",int(init_status),detail ? detail : "");
    CUpti_Profiler_DeviceSupported_Params p={CUpti_Profiler_DeviceSupported_Params_STRUCT_SIZE};
    p.cuDevice=0;
    auto support=cuptiProfilerDeviceSupported(&p);
    cuptiGetResultString(support,&detail);
    printf("support=%d %s device=%d architecture=%d sli=%d vgpu=%d confidential=%d cmp=%d\n",
           int(support),detail?detail:"",p.isSupported,p.architecture,p.sli,p.vGpu,p.confidentialCompute,p.cmp);
}
"""
            (root/"support.cpp").write_text(check_device)
            build=["g++","-I/usr/local/cuda/include","-I/usr/local/cuda/extras/CUPTI/include",
                   "-L/usr/local/cuda/lib64","-L/usr/local/cuda/extras/CUPTI/lib64","support.cpp",
                   "-lcuda","-lcupti","-o","support"]
            if command("support_build",build,10)==0:
                command("support",["./support"],10)
            # Inspect actual driver resolution when the counter library failed.
            env["LD_DEBUG"]="libs"
            env["LD_DEBUG_OUTPUT"]=str(root/"link")
            command("loader",probe,12)
            env.pop("LD_DEBUG")
            env.pop("LD_DEBUG_OUTPUT")
            libs=set()
            for path in root.glob("link.*"):
                for line in path.read_text(errors="replace").splitlines():
                    if any(w in line for w in ("libcuda.","libnvperf","libnvidia-","libcupti","libnvJitLink")):
                        if "calling init:" in line or "find library=" in line or "error:" in line:
                            libs.add(line.split(":",1)[-1].strip())
            meta["loaded"]=sorted(libs)[:100]
            paths=glob.glob("/usr/local/nvidia/lib*/libcuda.so.1")+glob.glob("/usr/lib/*/libcuda.so.1")
            # On a compatible host, prefer its driver over any toolkit compat library.
            native=[str(Path(p).parent) for p in paths if "compat" not in os.path.realpath(p)]
            meta["native_dirs"]=native
            if native:
                env["LD_LIBRARY_PATH"]=":".join(native+[env.get("LD_LIBRARY_PATH","")])
            if not native or not can_collect("native"):
                modes=[]
    else:
        command("tools",[nsys,"--version"],12)
        command("tools_compute",[ncu,"--version"],12)
        import glob
        arch=sorted(glob.glob("/opt/nvidia/nsight-systems/*/bin/nsys")+glob.glob("/opt/nvidia/nsight-systems/*/target-linux-x64/nsys"))
        arch+=sorted(glob.glob("/opt/nvidia/nsight-systems-*/bin/nsys"))
        chips=sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu")+glob.glob("/opt/nvidia/nsight-compute-*/ncu"))
        meta["tools"]=dict(systems=arch,compute=chips,region=os.getenv("MODAL_REGION"),provider=os.getenv("MODAL_CLOUD_PROVIDER"))
        print(meta["tools"],flush=True)
        probe=[sys.executable,"-c","import torch; t=torch.ones(2048,device='cuda'); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStart(); t.add_(3); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()"]
        def order(found,fallback):
            pool=[p for p in found if '2026.1' not in p and '2026.01' not in p and 'target-linux' not in p]
            return list(dict.fromkeys(pool[::-1]+[fallback]))
        for i,tool in enumerate(order(chips,ncu)[:1]):
            command("cversion"+str(i),[tool,"--version"],7)
            code=command("cprobe"+str(i),[tool,"--clock-control","none","--cache-control","none",
                "--metrics","dram__bytes_read.sum","--launch-count","1","--csv",*probe],24)
            if not code and "dram__bytes_read.sum" in (dest/("cprobe"+str(i)+".log")).read_text(errors="replace"):
                ncu=tool
                break
        else:
            modes=[m for m in modes if m!="compute"]
        for i,tool in enumerate(order(arch,nsys)[:1]):
            command("sversion"+str(i),[tool,"--version"],7)
            f=dest/("probe"+str(i))
            code=command("sprobe"+str(i),[tool,"profile","-t","cuda,nvtx","-s","none","--cpuctxsw=none",
                 "--cuda-graph-trace=node","--capture-range=cudaProfilerApi","--capture-range-end=stop","-f","true","-o",str(f),*probe],28)
            if not code and f.with_suffix(".nsys-rep").exists():
                nsys=tool
                break
        else:
            modes=[m for m in modes if m!="systems"]
    if "events" in modes:
        status=command("events",[*target,"events"],165)
        if status:
            modes=[]
    if "systems" in modes:
        command("systems",[nsys,"profile","-t","cuda,nvtx","-s","none","--cpuctxsw=none",
                 "--cuda-event-trace=false","--cuda-graph-trace=node","--capture-range=cudaProfilerApi","--capture-range-end=stop",
                 "-f","true","-o",str(dest/"graphs"),*target,"systems"],185)
        if (dest/"graphs.nsys-rep").exists():
            command("export_systems",[nsys,"export","--type","sqlite","-f","true",
                    "-o","out/graphs.sqlite","out/graphs.nsys-rep"],35)
    if "compute" in modes:
        metrics=["dram__bytes_read.sum","dram__bytes_write.sum","lts__t_sector_hit_rate.pct",
                 "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
                 "sm__warps_active.avg.pct_of_peak_sustained_active",
                 "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
                 "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
                 "sm__inst_executed.sum","gpu__time_duration.sum",
                 "sm__throughput.avg.pct_of_peak_sustained_elapsed",
                 "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                 "launch__registers_per_thread","launch__grid_size","launch__block_size"]
        command("compute",[ncu,"--clock-control","none","--cache-control","none",
                 "--profile-from-start","off","--nvtx","--metrics",",".join(metrics),
                 "-f","-o","out/hardware",*target,"compute"],190)
        if (dest/"hardware.ncu-rep").exists():
            command("export_compute",[ncu,"--import","out/hardware.ncu-rep","--page","raw",
                    "--csv","--print-units","base"],30,"hardware.csv")
            command("export_counter_details",[ncu,"--import","out/hardware.ncu-rep","--page","details",
                    "--csv","--print-units","base","--print-nvtx-rename","kernel"],18,"details.csv")
    for err in Path("/tmp").glob("nsight-compute-*.log"):
        if err.is_file():
            shutil.copyfile(err,dest/err.name)
    if not (dest/"graphs.sqlite").exists() and "systems" in requested and deadline-time.time()>62:
        # On machines where Nsight cannot convert GPU timestamps, retain NVTX host windows.
        # PyTorch's CUPTI pass records the GPU nodes under those same tags.
        command("ranges",[nsys,"profile","-t","nvtx","-s","none","--cpuctxsw=none",
            "-f","true","-o",str(dest/"ranges"),*target,"ranges"],120)
        if (dest/"ranges.nsys-rep").exists():
            command("export_ranges",[nsys,"export","--type","sqlite","-f","true",
                   "-o","out/ranges.sqlite","out/ranges.nsys-rep"],20)
    blob=io.BytesIO()
    with zipfile.ZipFile(blob,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in dest.rglob("*"):
            if f.is_file():
                z.write(f,f.relative_to(dest).as_posix())
        meta["finish"]=time.time()
        z.writestr("status.json",json.dumps(meta,indent=2))
    return blob.getvalue()


def launch(path,label,seconds,modes,legacy=False,request_profiling=False):
    OUT.mkdir(exist_ok=True)
    ledger=OUT/"ledger.json"
    prior=json.loads(ledger.read_text()) if ledger.exists() else []
    historical=json.loads((HERE/"results"/"ledger.json").read_text())
    published=json.loads((HERE/"results/compute/probes.json").read_text())
    # A private ledger and the published probe summary may refer to the same job.
    historical.extend(r for r in published if r["archive_sha256"] not in
                      {job.get("archive_sha256") for job in prior})
    if any(r["state"]=="open" or r["label"]==label for r in historical+prior) or (OUT/(label+".zip")).exists():
        raise ValueError("Review pending work or choose a new label")
    w=modal.Workspace.from_context()
    rate=dict(w.billing.rates())
    hourly=sum(float(rate[k])*n for k,n in
               (("gpu_hour_cost_h100",1),("cpu_hour_cost",8),("mem_gib_hour_cost",48)))
    usd=float(w.billing.summary().metered_cost)
    if label=="east":
        hourly*=1.75
    reserve=hourly*(seconds+85)/3600
    # The four original runs have settled. Unsettled jobs retain their estimates.
    settled=json.loads((HERE/"results"/"settled.json").read_text())["usd"]
    before=max(usd,16.64+sum(settled.get(r["label"],r["estimate"]) for r in historical+prior))
    print("Billed",usd,"floor",before,"reserve",reserve,"guard",before+reserve+.15,flush=True)
    if before+reserve+.15>CAP:
        raise RuntimeError("Cumulative cap")
    image=runtime()
    if legacy:
        if modes!=["compute"]:
            raise ValueError("The separate profiler pin is compute-only")
        image=image.apt_install("nsight-compute-2025.2.1").env(
            {"PHASE_NCU":"/opt/nvidia/nsight-compute/2025.2.1/ncu"})
    elif modes!=["compute"]:
        image=image.run_commands(INSTALL,EXTRA)
    if request_profiling:
        if modes!=["compute"]:
            raise ValueError("Only request profiling for compute mode")
        # Request the GPU profiler through the image spec. The provider decides
        # whether to grant it. No change to the host allowlist or host driver.
        image=image.env({"NVIDIA_DRIVER_CAPABILITIES":"compute,utility,profiling"})
    image=image.add_local_file(path,"/opt/pm.zip")
    volumes={"/weights":modal.Volume.from_name("phasemoe-3-qwen-2508b24-weights").read_only(),
             "/states":modal.Volume.from_name("phasemoe-3-qwen-2508b24-states").read_only(),
             "/compile":modal.Volume.from_name("phasemoe-2-349acd6-compile")}
    app=modal.App("phasemoe-nsight-"+label,include_source=False)
    runner=app.function(name="profile",serialized=True,image=image,volumes=volumes,
        gpu="H100!",region="us-east" if label=="east" else None,cpu=(2,8),memory=(8192,49152),max_containers=1,retries=0,
        timeout=seconds,startup_timeout=70,scaledown_window=2,single_use_containers=True)(profile)
    row=dict(label=label,modes=modes,seconds=seconds,before=usd,rate=hourly,legacy=legacy,request_profiling=request_profiling,
             reservation=reserve,state="open",package_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    prior.append(row)
    def save():
        ledger.write_text(json.dumps(prior,indent=2)+"\n")
    with modal.enable_output(),app.run():
        save()
        start=time.time()
        call=runner.spawn(start+seconds,modes)
        row["call_id"]=call.object_id
        save()
        try:
            data=call.get(timeout=seconds+35)
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
        dest=OUT/(label+".zip")
        dest.write_bytes(data)
        row.update(state="returned",estimate=min(reserve,(time.time()-start+65)*hourly/3600),
                   archive_sha256=hashlib.sha256(data).hexdigest())
        save()
        with zipfile.ZipFile(dest) as z:
            print([(r["step"],r["code"]) for r in json.loads(z.read("status.json"))["calls"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",action="store_true")
    p.add_argument("--legacy",action="store_true",help="Use Nsight Compute 2025.2.1")
    p.add_argument("--request-profiling",action="store_true",help="Request the profiling capability in the image spec")
    p.add_argument("--label",default="matched")
    p.add_argument("--seconds",type=int,default=425)
    p.add_argument("--modes",nargs="+",choices=["events","systems","compute"],default=["events","systems","compute"])
    a=p.parse_args()
    assert a.label.isalnum() and 80<=a.seconds<=500
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"profile.zip"
        pack(path,"blocks")
        with zipfile.ZipFile(path,"a",zipfile.ZIP_DEFLATED) as z:
            for name in ("t8_nsight/target.py","t8_nsight/direct.py","t8_parity/selection.json"):
                z.write(HERE.parent/name,name)
        print("pack",path.stat().st_size)
        if a.run:
            launch(path,a.label,a.seconds,a.modes,a.legacy,a.request_profiling)
