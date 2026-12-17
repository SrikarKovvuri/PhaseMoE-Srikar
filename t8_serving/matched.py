"""Exploratory, output-conditioned comparison. Matching a reply does not fix its batch."""
from statistics import median
import json
import argparse
from pathlib import Path
from zipfile import ZipFile

from analyze import table


def run(folder):
    with ZipFile(folder/"serving.zip") as z:
        samples = [json.loads(line) for line in z.read("samples.jsonl").splitlines()]
    rounds = {(r["arm"],r["rep"]):r["sample"]["requests"] for r in samples
              if r["kind"]=="timing" and r["concurrency"]==8}
    rows = []
    for rep in range(5):
        for a,x in zip(rounds["A",rep],rounds["X",rep],strict=True):
            assert a["id"]==x["id"] and a["expected"]==x["expected"]==128
            def tpot(req):
                ts=req["arrivals_ms"]
                return (ts[-1]-ts[0])/(len(ts)-1)
            rows.append(dict(rep=rep,prompt=a["id"],same=a["output_hash"]==x["output_hash"],
                             stock=tpot(a),candidate=tpot(x),ratio=tpot(a)/tpot(x)))
    table(folder/"matched_requests.csv",rows)
    for same in (True,False):
        subset=[row for row in rows if row["same"]==same]
        print("same response",same,"pairs",len(subset),"prompts",len({r["prompt"] for r in subset}),
              "median ratio",median(r["ratio"] for r in subset),
              "faster",sum(r["ratio"]>1 for r in subset))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path,nargs="?",default=Path(__file__).parent/"results/paired")
    run(p.parse_args().folder)

