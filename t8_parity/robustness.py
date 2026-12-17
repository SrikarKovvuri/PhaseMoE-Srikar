"""Preserve request group as the unit for block summaries and sensitivity checks."""
import csv
import json
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

HERE = Path(__file__).parent


def summary(rows, scope, key):
    result = dict(scope=scope, key=key, cases=len(rows))
    for clock in ("event","wall"):
        def times(arm):
            return [float(r[arm+"_"+clock]) for r in rows]
        a, y = times("A"), times("Y")
        paired = [x/z for x,z in zip(a,y)]
        for arm in ("A","A2","X","Y","f0","f1","f2"):
            result[arm+"_"+clock] = mean(times(arm))
        result.update({clock+"_ratio":mean(a)/mean(y),
                       clock+"_saved_us":mean(a)-mean(y),
                       clock+"_median_ratio":median(paired),
                       clock+"_min_ratio":min(paired),
                       clock+"_max_ratio":max(paired),
                       clock+"_wins":sum(v>1 for v in paired),
                       clock+"_above_105":sum(v>=1.05 for v in paired)})
    return result


def report(folder):
    with (folder/"blocks.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    with ZipFile(folder/"blocks.zip") as z:
        raw = [json.loads(line) for line in z.read("raw.jsonl").splitlines()]
    checked = [r["data"]["checks"]["Y"] for r in raw if r["kind"]=="test"]
    if len(checked)!=180 or len(rows)!=180 or raw[-1]["kind"]!="complete":
        raise ValueError("Incomplete block runs")
    for v in checked:
        if not (v["capture"]["output"]["bitwise"] and v["output"]["bitwise"] and
                v["changed_input"]["bitwise"] and v["replay"]["bitwise"] and v["independent"]["passed"]):
            raise ValueError("Failed output or replay check")
    print("worst independent L2", max(v["independent"]["relative_l2"] for v in checked))
    result = [summary(rows,"all","all"),
              summary([r for r in rows if r["step"]!="1"],"sensitivity","exclude_position_1")]
    for scope in ("group","layer","step","split"):
        def label(r):
            return r["split"]+"-"+r["group"] if scope=="group" else r[scope]
        for key in sorted({label(r) for r in rows}):
            part = [r for r in rows if label(r)==key]
            if scope=="group" and len(part)!=20:
                raise ValueError("Unbalanced group")
            result.append(summary(part,scope,key))
            if scope=="group":
                result.append(summary([r for r in rows if label(r)!=key],"omit_group",key))
    for r in result:
        if r["scope"] in ("group","all","sensitivity","step"):
            print(r["scope"],r["key"],round(r["event_ratio"],4),round(r["wall_ratio"],4),
                  r["event_above_105"],r["wall_above_105"])
    with (folder/"robustness.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__=="__main__":
    report(HERE/"results")
