"""Local Nsight Compute test with real Qwen route IDs and synthetic BF16 data."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZipFile

from t8_nsight.analyze import METRICS, OUT, check, num, stage, write


def cases():
    with ZipFile(OUT/"frozen.zip") as z:
        rows = [r for r in map(json.loads, z.read("events.jsonl").splitlines())
                if r["kind"] == "case"]
    check([int(r["name"]) for r in rows] == [62, 54, 19], "capture order")
    for r in rows:
        ids = r["ids"]
        check(len(ids) == 8 and all(len(row) == len(set(row)) == 8 for row in ids), "top-8 IDs")
        check(len(set(sum(ids, []))) == int(r["name"]), "expert count")
    return rows


def target(reverse=False, timing=None):
    import torch
    import triton
    from t8_nsight.direct import _direct
    from t8_parity import fused
    from t8_serving.validate import interleave

    cfg = tuple(json.loads((OUT.parents[1]/"t8_parity/selection.json").read_text())["config"])
    torch.manual_seed(987)
    torch.set_float32_matmul_precision("highest")
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                          triton=triton.__version__, config=cfg, seed=987)), flush=True)

    def rand(*shape):
        return torch.empty(shape, device="cuda", dtype=torch.bfloat16).normal_(0, .03)

    x = rand(8, 2048)
    w1, w2 = rand(256, 1024, 2048), rand(256, 2048, 512)
    packed = interleave(w1)
    p = torch.rand((8, 8), device="cuda").softmax(-1)
    owner = fused._expert
    rows = cases()
    arms = [("Y",owner), ("D",_direct)]
    if reverse:
        rows.reverse()
        arms.reverse()
    for row in rows:
        ids = torch.tensor(row["ids"], device="cuda", dtype=torch.int32)
        # Accumulate the independent reference in FP32 with TF32 disabled.
        ref = torch.empty_like(x, dtype=torch.float32)
        for i in range(8):
            g, u = (w1[ids[i]].float() @ x[i].float()).chunk(2, -1)
            mid = (torch.nn.functional.silu(g)*u).bfloat16().float()
            d = torch.bmm(w2[ids[i]].float(), mid.unsqueeze(-1)).squeeze(-1).bfloat16()
            ref[i] = (d.float()*p[i, :, None]).sum(0)
        outputs = {}
        for arm, kernel in arms:
            out = torch.empty_like(x)
            with patch.object(fused,"_expert",kernel):
                for _ in range(4):
                    fused.execute(x,packed,w2,p,ids,out,cfg)
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                fused.execute(x,packed,w2,p,ids,out,cfg)
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
            outputs[arm] = out
            rel = (torch.linalg.norm(out.float()-ref)/torch.linalg.norm(ref)).item()
            check(rel < .015, "FP32 reference discrepancy")
            print(json.dumps(dict(arm=arm, active=int(row["name"]), rel_l2=rel,
                                  ids_sha256=row["ids_sha256"])),flush=True)
        check(torch.equal(outputs["Y"].view(torch.int16), outputs["D"].view(torch.int16)),
              "grouped vs direct bit mismatch")
        if timing is not None:
            timing(x,packed,w2,p,ids,outputs,cfg,arms,int(row["name"]))
    print("All six local comparisons passed",flush=True)


def collect(ncu, dest, reverse=False):
    dest.mkdir(parents=True, exist_ok=False)
    common = [ncu,"--clock-control","none","--cache-control","none"]
    probe = common + ["--csv","--metrics","dram__bytes_read.sum","--launch-count","1",
                      sys.executable,"-c","import torch; torch.ones(1024, device='cuda');torch.cuda.synchronize()"]
    with (dest/"probe.log").open("w") as f:
        result = subprocess.run(probe,stdout=f,stderr=subprocess.STDOUT)
    text = (dest/"probe.log").read_text()
    print(text, flush=True)
    if result.returncode or "dram__bytes_read.sum" not in text:
        raise SystemExit("No usable hardware counters. See probe.log before profiling.")
    report = dest/"local.ncu-rep"
    cmd = common + ["--profile-from-start","off","--metrics",",".join(METRICS.values()),
                    "-o",str(report),sys.executable,"-m","t8_nsight.local","--check"]
    if reverse:
        cmd.append("--reverse")
    with (dest/"target.log").open("w") as f:
        subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    check("All six local comparisons passed" in (dest/"target.log").read_text(),"incomplete run")
    export = [ncu,"--import",str(report),"--csv","--page","raw","--print-units","base"]
    with (dest/"raw.csv").open("w") as f:
        subprocess.run(export, stdout=f, check=True)
    reduce_csv(dest,reverse)


def reduce_csv(dest,reverse=False):
    write(dest/"local_counters.csv", parse_csv(dest, reverse))
    print(dest/"local_counters.csv")


def parse_csv(dest,reverse=False):
    with (dest/"raw.csv").open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f)
        units = next(reader)
        rows = list(reader)
    check(len(rows)==18, "expected exactly 18 launches")
    check(all(units[METRICS[k]]=="byte" for k in ("read_B","write_B")), "bad byte units")
    table = []
    for case in (reversed(cases()) if reverse else cases()):
        for arm in (("D","Y") if reverse else ("Y","D")):
            for label in ("fc1","fc2","combine"):
                r = rows.pop(0)
                data = {k:num(r.get(v)) for k,v in METRICS.items()}
                name = r["Kernel Name"]
                check(stage(name,data["grid"])==label, f"unexpected kernel {name}")
                if label!="combine":
                    check(("_direct" if arm=="D" else "_expert") in name, "wrong projection")
                check(data["read_B"] is not None, "missing DRAM measurement")
                table.append(dict(active=int(case["name"]),arm=arm,stage=label,**data))
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ncu", default=shutil.which("ncu"))
    p.add_argument("--check", action="store_true", help="Check both implementations without starting ncu")
    p.add_argument("--out", type=Path)
    p.add_argument("--reverse",action="store_true",help="Reverse case order and run direct first")
    args = p.parse_args()
    if args.check:
        target(args.reverse)
    elif args.ncu and args.out:
        collect(args.ncu, args.out.resolve(),args.reverse)
    else:
        p.error("Provide --ncu and a new --out directory, or --check")
