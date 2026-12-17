"""Check scheduling variability and first-divergence scores using local records."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from analyze import table


def analyze(folder):
    with ZipFile(folder/"serving.zip") as z:
        records = [json.loads(line) for line in z.read("samples.jsonl").splitlines()]
    per = defaultdict(lambda:{"A":[],"X":[]})
    for rec in records:
        if rec["kind"]!="timing":
            continue
        for req in rec["sample"]["requests"]:
            per[rec["concurrency"],req["id"]][rec["arm"]].append((rec["rep"],req["output_hash"]))
    outputs = []
    for (c,tag), arms in sorted(per.items()):
        a,x = [dict(arms[key]) for key in ("A","X")]
        shared=sorted(set(a)&set(x))
        if not shared:
            continue
        outputs.append(dict(concurrency=c,prompt=tag,paired=len(shared),
            identical=sum(a[k]==x[k] for k in shared),
            stock_distinct=len(set(a.values())),candidate_distinct=len(set(x.values())),
            shared_completions=len(set(a.values())&set(x.values()))))
    table(folder/"output_stability.csv",outputs)
    for c in (6,7,8):
        cases=[r for r in outputs if r["concurrency"]==c]
        print(c,len(cases),"prompts. Stable within each variant",
              [sum(r[k]==1 for r in cases) for k in ("stock_distinct","candidate_distinct")],
              "always identical",sum(r["identical"]==r["paired"] for r in cases),
              "no common completion",sum(r["shared_completions"]==0 for r in cases))
    quality = json.loads((folder/"quality.json").read_text())
    changes=[]
    for key in ("A0_vs_X0","A0_vs_A1","X0_vs_X1","A1_vs_X1"):
        for d in quality.get(key,{}).get("first_differences",[]):
            a,x = str(d["stock"]),str(d["variant"])
            p,q = d["stock_scores"],d["variant_scores"]
            changes.append(dict(pair=key,prompt=d["id"],position=d["step"]+1,
                left_token=a,right_token=x,left_margin=p[a]-p[x] if x in p else None,
                right_margin=q[x]-q[a] if a in q else None))
    table(folder/"divergences.csv",changes)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path,nargs="?",default=Path(__file__).parent/"results/paired")
    analyze(parser.parse_args().folder)

