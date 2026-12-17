"""Recompute streaming metrics and quality from a paired Qwen serving archive."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from cross_hardware_validation.benchmarks.serving.common import digest, metrics, quantile, read
from cross_hardware_validation.benchmarks.serving.gates import compare

METRICS = ("tok_s", "itl_p50_ms", "itl_p95_ms", "itl_p99_ms", "ttft_p50_ms",
           "ttft_p95_ms", "ttft_p99_ms", "tpot_p50_ms", "tpot_p95_ms", "e2e_p95_ms")


def table(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def evaluate(data, task):
    result = deepcopy(data)
    if result["request_digest"] != digest(task) or result["metrics"]["failures"]:
        raise ValueError("Wrong request plan or failed request")
    itl, ttft = [], []
    for req, spec in zip(result["requests"], task["requests"], strict=True):
        if (req["id"], req["input_tokens"], req["expected"]) != (spec["id"],spec["input"],spec["n"]):
            raise ValueError("Broken request pairing")
        if req["error"] or req["finish"]!="length" or len(req["output_hash"])!=64:
            raise ValueError("Incomplete output")
        times = req["arrivals_ms"]
        if len(times)!=spec["n"] or sum(req["chunks"])!=len(times):
            raise ValueError("Wrong stream length")
        itl.extend(b-a for a,b in zip(times,times[1:]))
        ttft.append(times[0])
        req["tokens"] = [0] * len(times)
    m = metrics(result)
    if m != result["metrics"]:
        raise ValueError("Inconsistent raw arrival times")
    return dict(m,itl_p99_ms=quantile(itl,0.99),ttft_p99_ms=quantile(ttft,0.99))


def quality(a,b):
    delta = compare(a,b)
    identical = 0
    for x,y in zip(a["requests"],b["requests"],strict=True):
        identical += x["tokens"]==y["tokens"]
    delta["identical_responses"] = identical
    delta["responses"] = len(a["requests"])
    return delta


def inspect_coverage(z,arm,c):
    base = f"traces/{arm}/c{c}"
    observed = json.loads(z.read(base+".json"))
    steps = json.loads(gzip.decompress(z.read(base+".raw.json.gz")))["steps"]
    assert len(steps)==observed["steps"]
    assert dict(Counter(str(s["executed"]) for s in steps))=={k:v//40 for k,v in observed["shapes"].items()}
    decode = [s for s in steps if s["phase"]=="decode"]
    t8 = [s for s in decode if s["executed"]==8]
    return dict(arm=arm,concurrency=c,steps=len(steps),decode_steps=len(decode),
                executed_eight=len(t8),full_eight=sum(s["live"]==8 and s["requests"]==8 for s in t8),
                padded_eight=sum(s["live"]!=8 for s in t8),fraction=len(t8)/max(1,len(decode)),
                other_eight=sum(s["phase"]!="decode" and s["executed"]==8 for s in steps))


def analyze(path):
    z = zipfile.ZipFile(path)
    rows = [json.loads(line) for line in z.read("samples.jsonl").splitlines()]
    print(json.loads(z.read("status.json")))
    print(Counter((r["arm"],r["kind"]) for r in rows))
    output = path.parent
    samples, results, controls, completed, configs = {}, {}, {}, {}, {}
    coverage, raw, pairs, stats = [], [], [], []
    for r in rows:
        arm, kind = r["arm"],r["kind"]
        if kind=="plan":
            configs[arm]=r["trials"]
        elif kind=="ready":
            status = r["status"]
            assert len(status["backends"])==40
            assert set(status["backends"].values())=={"FlashInferCuteDSLSm90Experts"}
            assert r["options"]["moe_backend"]=="auto"
            if arm=="X":
                assert status["capture_layers"]==list(range(40))
            print("startup",arm,round(r["startup"],1),r["graph"],r["sizes"],status.get("dispatch_counts"))
        elif kind=="quality":
            controls[arm,r["rep"]]=r["sample"]
        elif kind=="complete":
            completed[arm]=r
        elif kind in ("timing","repeat","prime","replay"):
            c,rep=r["concurrency"],r["rep"]
            task=configs[arm][str(rep)]["decode_c"+str(c)]
            key=(arm,kind,c,rep)
            assert key not in samples
            samples[key]=r["sample"]
            results[key]=m=evaluate(r["sample"],task)
            raw.append(dict(arm=arm,kind=kind,c=c,rep=rep,epoch=r["epoch"],**m))
            if kind=="replay" and f"traces/{arm}/c{c}.json" in z.namelist():
                coverage.append(inspect_coverage(z,arm,c))
    table(output/"trials.csv",raw)
    table(output/"coverage.csv",coverage)
    if set(configs)!={"A","X"} or configs["A"]!=configs["X"]:
        print("Incomplete pair. No contemporaneous serving comparison.")
        return
    ready=[r for r in rows if r["kind"]=="ready"]
    if len(ready)==2:
        assert all(ready[0][k]==ready[1][k] for k in ("graph","sizes"))
        assert {k:v for k,v in ready[0]["options"].items() if k!="worker_extension_cls"} == {
               k:v for k,v in ready[1]["options"].items() if k!="worker_extension_cls"}
    quality_data = {}
    for a,i,b,j in (("A",0,"X",0),("A",0,"A",1),("X",0,"X",1),("A",1,"X",1)):
        if (a,i) in controls and (b,j) in controls:
            quality_data[f"{a}{i}_vs_{b}{j}"]=quality(controls[a,i],controls[b,j])
    for arm in ("A","X"):
        if (arm,0) not in controls:
            continue
        for file in ("00_A","01_B"):
            base=ROOT/"qwen35_validation/results/serving/recheck/gates"/(file+".json.gz")
            if base.exists():
                quality_data[f"archived_{file}_vs_{arm}"]=quality(read(base),controls[arm,0])
    (output/"quality.json").write_text(json.dumps(quality_data,indent=2)+"\n")
    print("quality",{k:(v["identical_responses"],[item["step"] for item in v["first_differences"]])
                     for k,v in quality_data.items()})

    for label, left, right in (("A_X",("A","timing"),("X","timing")),
                                ("A_repeat",("A","timing"),("A","repeat")),
                                ("X_repeat",("X","timing"),("X","repeat"))):
        for c in (8,6,7):
            cohort=[]
            for rep in range(5):
                k=(*left,c,rep)
                j=(*right,c,rep)
                if k not in samples or j not in samples:
                    continue
                a,b=samples[k],samples[j]
                assert a["request_digest"]==b["request_digest"]
                same=sum(x["output_hash"]==y["output_hash"] for x,y in
                         zip(a["requests"],b["requests"],strict=True))
                pair=dict(label=label,c=c,rep=rep,matching=same,total=len(a["requests"]))
                for field in METRICS:
                    l,r=results[k][field],results[j][field]
                    pair["left_"+field]=l
                    pair["right_"+field]=r
                    pair[field]=r/l if field=="tok_s" else l/r
                cohort.append(pair)
            pairs.extend(cohort)
            if not cohort:
                continue
            for field in METRICS:
                ratios=[r[field] for r in cohort]
                stats.append(dict(label=label,c=c,metric=field,rounds=len(cohort),
                    left=median(r["left_"+field] for r in cohort),right=median(r["right_"+field] for r in cohort),
                    paired_ratio=median(ratios),minimum=min(ratios),maximum=max(ratios),
                    wins=sum(v>1 for v in ratios),matching=sum(r["matching"] for r in cohort),
                    total=sum(r["total"] for r in cohort)))
    table(output/"pairs.csv",pairs)
    table(output/"summary.csv",stats)
    print("completed",sorted(completed))
    for r in stats:
        if r["metric"] in ("tok_s","itl_p50_ms","itl_p95_ms","ttft_p95_ms"):
            print(r["label"],r["c"],r["metric"]," ".join(f"{r[k]:.4f}" for k in
                  ("left","right","paired_ratio","minimum","maximum")),r["wins"],r["matching"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("path",nargs="?",type=Path,default=HERE/"results/paired/serving.zip")
    analyze(parser.parse_args().path)

