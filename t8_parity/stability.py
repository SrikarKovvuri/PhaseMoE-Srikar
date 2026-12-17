"""Hash agreement in real greedy streaming. No score or position can be inferred from a hash."""
import csv
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def compare(path):
    with ZipFile(path) as z:
        rows = [json.loads(line) for line in z.read("raw.jsonl").splitlines()]
    arms = [r["arm"] for r in rows if r["kind"] == "complete"]
    plans = {r["arm"]:r["trials"] for r in rows if r["kind"]=="plan"}
    timing, checks = {}, []
    for r in rows:
        kind = r["kind"]
        if kind not in ("prime","timing","repeat","replay") or r["concurrency"]!=8:
            continue
        arm = r["arm"]
        i = r["rep"]
        plan = plans[arm][str(i)]["decode_c8"]
        actual = r["sample"]["requests"]
        if len(actual)!=32 or r["sample"]["metrics"]["failures"]:
            raise ValueError("Invalid C8 stream")
        bucket = {}
        for j in range(0,32,8):
            wave = plan["requests"][j:j+8]
            group = tuple(q["token_hash"] for q in wave)
            for k,q in enumerate(wave):
                req = actual[j+k]
                if req["id"] != q["id"] or req["expected"]!=128 or len(req["output_hash"])!=64:
                    raise ValueError("Unexpected request")
                key = (group,k)
                if key in bucket:
                    raise ValueError("Repeated prompt in round")
                bucket[key] = req["output_hash"]
        timing[arm,kind,i] = bucket

    def audit(a,ka,i,b,kb,j):
        x,y = timing[a,ka,i],timing[b,kb,j]
        shared = x.keys() & y.keys()
        if not shared:
            return
        checks.append(dict(left=a,left_kind=ka,left_rep=i,right=b,right_kind=kb,right_rep=j,
                           matching=sum(x[k]==y[k] for k in shared),total=len(shared),
                           same_manifest=tuple(x)==tuple(y)))

    for a in arms:
        for i,j in combinations(range(5),2):
            audit(a,"timing",i,a,"timing",j)
        for i in (0,2,4):
            audit(a,"timing",i,a,"repeat",i)
    for a,b in combinations(arms,2):
        for i in range(5):
            audit(a,"timing",i,b,"timing",i)
        for i in (0,2,4):
            audit(a,"repeat",i,b,"repeat",i)
        for kind in ("prime","replay"):
            audit(a,kind,0,b,kind,0)
    with path.with_name(path.stem+"_stability.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(checks[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(checks)

    # Comparing prompt rotations changes the order in which waves ran.
    # It does not guarantee equal execution schedules or identical live batches.
    for arm in arms:
        by_key = defaultdict(set)
        for i in range(5):
            for k,v in timing[arm,"timing",i].items():
                by_key[k].add(v)
        print(path.stem,arm,len(by_key),"unique prompts,",
              sum(len(s)>1 for s in by_key.values()),"with multiple outputs in timing")
    for label in ("timing","repeat","prime","replay"):
        data = [x for x in checks if x["left_kind"]==x["right_kind"]==label and
                {x["left"],x["right"]}=={"A","Y"}]
        print(label, sum(x["matching"] for x in data),"/",sum(x["total"] for x in data))


if __name__=="__main__":
    for stage in ("serve","repeat"):
        path = HERE/"results"/(stage+".zip")
        if path.exists():
            compare(path)
