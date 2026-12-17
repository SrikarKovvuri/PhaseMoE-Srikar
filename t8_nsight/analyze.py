"""Reconcile raw CUDA event, graph node and kernel counter measurements."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sqlite3
from statistics import median
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"


def check(ok, info):
    if not ok:
        raise ValueError(info)


def write(path,rows):
    if not rows:
        return
    with path.open("w",newline="",encoding="utf-8") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(z,part):
    return list(map(json.loads,z.read(part+".jsonl").splitlines()))


def verify(z,part,archive):
    data=read(z,part)
    setup,=[r for r in data if r["kind"]=="setup"]
    check(data[-1]["kind"]=="complete",part+" incomplete")
    cfg=setup["config"]
    check(cfg==[8,1,"fma",128,4],"wrong kernel")
    for key in ("versions","config","device"):
        print(key,setup[key])
    print("tactics",setup["factory"]["warmups"]["8"])
    check(setup["factory"]["automatic"]["compute"]=="FlashInferCuteDSLSm90Experts","backend")
    cases={int(r["name"]):r for r in data if r["kind"]=="case"}
    check(set(cases)=={19,54,62},"wrong inputs")
    for k,row in cases.items():
        a,=[r for r in archive if r["kind"]=="test" and r["sha256"]==row["sha256"]]
        check(a["data"]["layer"]==0 and a["data"]["active"]==k,"wrong layer")
        for field in ("ids","x_sha256","ids_sha256","weights_sha256"):
            check(a["data"][field]==row[field],f"{k} input mismatch {field}")
    for r in data:
        if r["kind"]=="skipped":
            print("skipped",r["arm"],r["mode"],r["error"][-360:])
    if part in ("events","ranges","fallback"):
        graphs=[r for r in data if r["kind"]=="graphs"]
        expected={"A","A2","Y","D","C","B","M"}
        if setup.get("pinned_A"):
            check(setup["pinned_A"]==[64,[[64,64],1],[[64,128],[1,1],False]],"stock tactic")
            expected.add("G")
        check({(r["active"],r["mode"]) for r in graphs}==
              {(n,m) for n in cases for m in ("full","routed")},"missing graph case")
        check(all(set(r["exact"])==expected for r in graphs),"graph output mismatch")
    return data


def events(records,prefix=""):
    rows=[]
    pairs=[]
    for rec in records:
        if rec["kind"]!="timing":
            continue
        active=rec["active"]
        mode=rec["mode"]
        t=rec["stats"]
        data={k.split("/")[0]:v for k,v in t["samples_us"].items()}
        check(len(t["orders"])==71 and all(sorted(i)==sorted(t["samples_us"]) for i in t["orders"]),"unbalanced timing")
        for clock in ("event","wall"):
            values={k:median(v[clock]) for k,v in data.items()}
            for arm,d in data.items():
                check(len(d[clock])==71 and min(d[clock])>0,"bad timing")
                rows.append(dict(mode=mode,active=active,clock=clock,arm=arm,median_us=values[arm],
                       min_us=min(d[clock]),max_us=max(d[clock]),samples=len(d[clock])))
            for a,b in (("A","Y"),("G","Y"),("A","A2"),("D","Y"),("A","C"),("A","M"),("M","B"),
                        ("C","B"),("B","Y"),("C","Y")):
                if a not in data or b not in data:
                    continue
                diff=[l-r for l,r in zip(data[a][clock],data[b][clock],strict=True)]
                pairs.append(dict(mode=mode,active=active,clock=clock,base=a,other=b,
                        base_us=values[a],other_us=values[b],speedup=values[a]/values[b],
                        saved_us=values[a]-values[b],paired_difference_us=median(diff),
                        wins=sum(x>0 for x in diff),rounds=len(diff)))
            if clock=="event":
                print(mode,active,{k:round(v,3) for k,v in values.items()})
    check(len([p for p in pairs if p["base"]=="A" and p["other"]=="Y"])==12,"missing pairs")
    write(OUT/(prefix+"latency.csv"),rows)
    write(OUT/(prefix+"comparisons.csv"),pairs)


def intervals(ranges):
    bounds=sorted(ranges)
    hi=bounds[0][0]
    total=union=0
    for a,b in bounds:
        check(b>=a,"negative interval")
        union+=max(b-max(a,hi),0)
        hi=max(hi,b)
        total+=b-a
    span=hi-bounds[0][0]
    return dict(span_us=span/1000,union_us=union/1000,gaps_us=(span-union)/1000,
                sum_us=total/1000,overlap_us=(total-union)/1000)


def stage(name, grid):
    s=name.lower()
    if "routingindices" in s or "moesort" in s:
        return "map"
    if "unpermute" in s or "_combine" in s:
        return "combine"
    if "gather" in s and "grouped" in s:
        return "fc1"
    if "finalize" in s and "grouped" in s:
        return "fc2"
    if "_expert" in s or "_direct" in s:
        if grid==1024:
            return "fc1"
        if grid==2048:
            return "fc2"
    return "other"


def cupti_rows(z,prefix="cupti_",with_nsight=False):
    trace=json.loads(z.read("cup.json"))["traceEvents"]
    ranges=[(round(r["ts"]*1000),round((r["ts"]+r["dur"])*1000),r["name"]) for r in trace if
            r.get("cat")=="user_annotation" and r.get("name","").startswith("PM_")]
    kernel=[]
    strings={}
    for r in trace:
        if r.get("cat")!="kernel":
            continue
        a=r["args"]
        start=round(r["ts"]*1000)
        key=len(strings)
        strings[key]=r["name"]
        kernel.append((start,start+round(r["dur"]*1000),key,a["stream"],*a["grid"],*a["block"]))
    check(len(ranges)==432,"incomplete CUPTI coverage")
    ranges.sort()
    expected={f"PM_{mode}_{n}_{arm}_{i:02}" for mode in ("full","routed")
              for n in (19,54,62) for arm in ("A","A2","B","C","M","D","G","Y") for i in range(9)}
    check({t for _,_,t in ranges}==expected,"wrong CUPTI replay labels")
    if with_nsight:
        # Different clocks. Match by unique replay tag and order, never by offset.
        records=list(csv.DictReader(io.StringIO(z.read("nvtx.csv").decode())))
        check([r["tag"] for r in records]==[t for _,_,t in ranges],"NVTX and CUPTI tags disagree")
        prev=0
        for r in records:
            lo,hi=int(r["start_ns"]),int(r["end_ns"])
            check(prev<=lo<hi,"invalid NVTX interval")
            prev=hi
    return summarize(sorted(kernel),strings,ranges,9,prefix)


def system_rows(z,data):
    db=sqlite3.connect(":memory:")
    db.deserialize(z.read("graphs.sqlite"))
    db.execute("PRAGMA query_only=ON")
    strings=dict(db.execute("SELECT id,value FROM StringIds"))
    kernel=db.execute("SELECT start,end,demangledName,streamId,gridX,gridY,gridZ,blockX,blockY,blockZ FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
    ranges=db.execute("SELECT start,end,coalesce(text,(SELECT value FROM StringIds WHERE id=textId)) FROM NVTX_EVENTS WHERE end IS NOT NULL AND eventType=59 ORDER BY start").fetchall()
    ranges=[v for v in ranges if v[2] and v[2].startswith("PM_")]
    declared,=[r["tags"] for r in data if r["kind"]=="windows"]
    check([v[2] for v in ranges]==declared and len(declared)==len(set(declared)),"NVTX coverage")
    return summarize(kernel,strings,ranges,17,"nsys_")


def summarize(kernel,strings,ranges,n,prefix):
    launches,windows=[],[]
    shapes=defaultdict(set)
    for lo,hi,tag in ranges:
        _,mode,count,arm,rep=tag.split("_")
        inside=[k for k in kernel if lo<=k[0] and k[1]<=hi]
        check(inside,tag+" missing nodes")
        base=min(k[0] for k in inside)
        dims=dict(mode=mode,active=int(count),arm=arm,rep=int(rep))
        names=[]
        for idx,(start,end,symbol,stream,gx,gy,gz,bx,by,bz) in enumerate(inside):
            name=strings[symbol]
            what=stage(name,gx)
            names.append(what)
            launches.append(dict(**dims,seq=idx,stage=what,start_us=(start-base)/1000,
                                end_us=(end-base)/1000,duration_us=(end-start)/1000,
                                stream=stream,gx=gx,gy=gy,gz=gz,bx=bx,by=by,bz=bz,symbol=name))
        shapes[mode,arm].add(tuple(names))
        windows.append(dict(**dims,nodes=len(inside),**intervals([(v[0],v[1]) for v in inside])))
    check(all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:])),"Overlapping host ranges")
    if prefix!="nsys_":
        check(len(launches)==len(kernel),"Unassigned kernel activity")
    print(prefix,len(kernel),len(launches),len(windows))
    for g in sorted(shapes):
        if g[0]=="routed" or g[1] in ("A","Y"):
            print(g,len(shapes[g]),next(iter(shapes[g])))
    write(OUT/(prefix+"kernels.csv"),launches)
    write(OUT/(prefix+"windows.csv"),windows)
    sums=[]
    for key in sorted({(r["mode"],r["active"],r["arm"]) for r in windows}):
        mode,active,arm=key
        group=[r for r in windows if (r["mode"],r["active"],r["arm"])==key]
        check(len(group)==n and len(set(r["nodes"] for r in group))==1,"irregular launch count")
        med={f:median(r[f] for r in group) for f in group[0] if f.endswith("_us")}
        times={}
        for kind in ("map","fc1","fc2","combine"):
            part=[r for r in launches if (r["mode"],r["active"],r["arm"])==key and r["stage"]==kind]
            times[kind+"_us"]=median(r["duration_us"] for r in part) if part else 0.
        sums.append(dict(mode=mode,active=active,arm=arm,replays=len(group),nodes=group[0]["nodes"],**med,**times))
        if mode=="routed" and arm in ("A","Y","D"):
            print(key,{k:round(v,2) for k,v in {**med,**times}.items()})
    write(OUT/(prefix+"timeline.csv"),sums)
    return launches


METRICS={
    "read_B":"dram__bytes_read.sum",
    "write_B":"dram__bytes_write.sum",
    "L2_hit_pct":"lts__t_sector_hit_rate.pct",
    "tensor_active_pct":"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "occupancy_pct":"sm__warps_active.avg.pct_of_peak_sustained_active",
    "long_scoreboard_pct":"smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "short_scoreboard_pct":"smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "instructions":"sm__inst_executed.sum",
    "duration_ns":"gpu__time_duration.sum",
    "sm_throughput_pct":"sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_throughput_pct":"dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "registers":"launch__registers_per_thread",
    "grid":"launch__grid_size","threads":"launch__block_size"}


def num(value):
    if not value or value=="n/a":
        return None
    return float(value.replace(",",""))


def counters(z,records):
    targets=[r["tag"] for r in records if r["kind"]=="target"]
    verified=[r["tag"] for r in records if r["kind"]=="verified"]
    check(verified==targets and len(set(targets))==9,"unverified target")
    buf=z.read("hardware.csv").decode("utf-8-sig")
    lines=buf.splitlines()
    index=next(i for i,l in enumerate(lines) if "Kernel Name" in l)
    reader=csv.DictReader(io.StringIO("\n".join(lines[index:])))
    units=next(reader)
    print("units",{k:units.get(v) for k,v in METRICS.items()})
    rows=list(reader)
    by_stage=[]
    for tag in targets:
        _,_,count,arm=tag.split("_")
        order=["map","fc1","fc2","combine"] if arm=="A" else ["fc1","fc2","combine"]
        for kind in order:
            r=rows.pop(0)
            vals={k:num(r.get(m)) for k,m in METRICS.items()}
            name=r["Kernel Name"]
            check(stage(name,vals["grid"])==kind,(tag,kind,name))
            check(units[METRICS["read_B"]]=="byte" and units[METRICS["write_B"]]=="byte","bad units")
            by_stage.append(dict(active=int(count),arm=arm,stage=kind,id=r["ID"],**vals,symbol=name))
    check(not rows,"Extra NCU records")
    write(OUT/"counters.csv",by_stage)
    for tag in targets:
        _,_,count,arm=tag.split("_")
        proj=[r for r in by_stage if r["active"]==int(count) and r["arm"]==arm and r["stage"] in ("fc1","fc2")]
        print(arm,count,"FC1+FC2 MB",round(sum(r["read_B"] for r in proj)/1e6,2),
              "SM%",[r["sm_throughput_pct"] for r in proj],
              "HBM%",[r["dram_throughput_pct"] for r in proj])


def run(archives):
    with ZipFile(HERE.parent/"t8_parity/results/blocks.zip") as old:
        archive=list(map(json.loads,old.read("raw.jsonl").splitlines()))
    for path in archives:
        digest=sha256(path.read_bytes()).hexdigest()
        if path.resolve().parent==OUT:
            ledger=json.loads((OUT/"ledger.json").read_text())
            entry,=[r for r in ledger if r["label"]==path.stem]
            check(digest==entry["archive_sha256"],f"Archive hash mismatch: {path}")
        with ZipFile(path) as z:
            print(path,digest)
            for part in ("events","systems","compute","fallback","ranges"):
                if (part+".jsonl") not in z.namelist():
                    continue
                if not read(z,part) or read(z,part)[-1]["kind"]!="complete":
                    print("INCOMPLETE",part)
                    continue
                rows=verify(z,part,archive)
                if part=="events":
                    events(rows,"" if rows[0].get("pinned_A") else "auto_")
                if part=="fallback" and "cup.json" in z.namelist():
                    cupti_rows(z)
                if part=="ranges":
                    cupti_rows(z,"east_",with_nsight=True)
                if part=="systems":
                    system_rows(z,rows)
                if part=="compute":
                    counters(z,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archives",type=Path,nargs="*",default=[OUT/n for n in ("matched.zip","frozen.zip","instruments.zip","east.zip")])
    run(p.parse_args().archives)
