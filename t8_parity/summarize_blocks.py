"""Verify archived block checks, recover the frozen config and summarize GPU and host time."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean,median
import sys
from zipfile import ZipFile

HERE=Path(__file__).parent


def run(path):
    z=ZipFile(path)
    records=[json.loads(line) for line in z.read("raw.jsonl").splitlines()]
    print(json.loads(z.read("status.json")))
    print(Counter(r["kind"] for r in records))
    for kind in ("unsupported","stage_error"):
        bad=[r for r in records if r["kind"]==kind]
        if bad:
            print(kind,bad[0]["trace"][-380:])
    freeze,=[r for r in records if r["kind"]=="freeze"]
    print("freeze",freeze)
    assert freeze["key"]==min(freeze["scores"],key=freeze["scores"].get)
    assert freeze["config"]==records[0]["tiles"][int(freeze["key"][1:])]
    tests=[r for r in records if r["kind"]=="test"]
    routes={(r["split"],r["group"],r["step"],r["layer"]):r for r in
        map(json.loads,(HERE.parent/"qwen35_validation/results/capture/cases.jsonl").read_text().splitlines())}
    slots=set()
    cases=[]
    for r in tests:
        d=r["data"]
        idx=(r["split"],r["group"],r["step"],d["layer"])
        assert idx not in slots and idx[0] in ("heldout","unseen") and routes[idx]["ids"]==d["ids"]
        assert routes[idx]["sha256"]==r["sha256"] and r["time"]>freeze["time"]
        assert not d["synthetic"] and not d["routed_only"] and d["specs"]["Y"][1]==freeze["config"]
        slots.add(idx)
        arms=list(d["checks"])
        assert d["rounds"]==len(d["timing"]["orders"])==31
        assert all(sorted(t)==sorted(a+"/graph" for a in arms) for t in d["timing"]["orders"])
        case=dict(split=idx[0],group=idx[1],step=idx[2],layer=idx[3],active=d["active"])
        for arm,ck in d["checks"].items():
            assert ck["ordered_ids_exact"] and ck["probabilities_exact"] and ck["shared_exact"]
            assert ck["capture"]["ordered_ids_exact"] and ck["capture"]["probabilities_exact"]
            assert ck["passed"]
            if arm not in ("A","A2"):
                assert d["dispatch"][arm]["custom_called"]
            case[arm+"_exact"]=ck["output"]["bitwise"]
            case[arm+"_l2"]=ck["output"]["relative_l2"]
            for clock in ("event","wall"):
                vals=d["timing"]["samples_us"][arm+"/graph"][clock]
                assert len(vals)==31 and min(vals)>0
                case[arm+"_"+clock]=median(vals)
        cases.append(case)
    if not cases:
        raise ValueError("No evaluation cases")
    with path.with_name("blocks.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(cases[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(cases)
    if records[-1]["kind"]=="complete":
        assert len(slots)==180
    for a in arms:
        for clock in ("event","wall"):
            ref=mean(r["A_"+clock] for r in cases)
            t=mean(r[a+"_"+clock] for r in cases)
            print(a,clock,round(t,3),round(ref/t,5),sum(r[a+"_"+clock]<r["A_"+clock] for r in cases),
                  "exact",sum(r[a+"_exact"] for r in cases),"worst",max(r[a+"_l2"] for r in cases))
    checks=[r["results"]["Y"] for r in records if r["kind"]=="stages" and "Y" in r["results"]]
    for field in ("mid","down","routed"):
        print(field,"probes",len(checks),"mismatches",sum(x[field]["different"] for x in checks),
              "of",sum(x[field]["elements"] for x in checks))
    output={"key":freeze["key"],"config":freeze["config"],"source":hashlib.sha256(path.read_bytes()).hexdigest()}
    dest=HERE/"selection.json"
    if dest.exists():
        assert json.loads(dest.read_text())==output
    else:
        dest.write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"results/blocks.zip")

