"""Export paired per-seed latencies and analytical metrics from archived runs (CPU only)."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

BASE=Path(__file__).resolve().parent


def read(name):
    with gzip.open(BASE/"raw"/name,"rt") as f:
        data=json.load(f)
    if data["status"]!="complete": raise ValueError(name)
    return data


def lat(row,k,clock="wall"):
    return median(row["timing"]["samples_us"][k][clock])


def csvout(name,rows):
    with (BASE/name).open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def baselines():
    rows=[]
    for r in read("baselines.json.gz")["rows"]:
        for clock in ("event","wall","submit"):
            vals={k:lat(r,k,clock) for k in r["timing"]["samples_us"]}
            rows.append(dict(T=r["t"],seed=r["seed"],routes=r["route_mode"],clock=clock,
                             **vals,eager_ceiling=vals["B1"]/vals["B3"],graph_ceiling=vals["B2"]/vals["B4"]))
    csvout("baselines.csv",rows)


def scaling():
    rows=[]
    for r in read("scaling.json.gz")["rows"]:
        for stage,facts in r["scopes"].items():
            us=lat(r,"graph_"+stage,"event")
            rows.append(dict(E=r["e"],mean_M=r["mean_m"],shape=r["kind"],seed=r["seed"],stage=stage,
                             tiles=r["useful_row_tiles"],capacity=r["launched_row_tiles"],
                             fraction_useful=r["useful_grid_fraction"],graph_gpu_us=us,
                             eager_gpu_us=lat(r,stage,"event"),graph_wall_us=lat(r,"graph_"+stage),
                             unique_GBps=facts["unique_weight_bytes"]/us/1000,
                             useful_TFLOPs=facts["useful_flops"]/us/1e6,**facts))
    csvout("scaling.csv",rows)


def comparison():
    rows=[]
    for r in read("confirm.json.gz")["rows"]:
        o=r["occupancy"][0]
        for mode,pre in (("eager",""),("graph","graph_")):
            for clock in ("event","wall","submit"):
                vals={k:lat(r,pre+k,clock) if pre+k in r["timing"]["samples_us"] else None for k in ("B","F","D","P")}
                rows.append(dict(T=r["t"],kind=r["kind"],seed=r["seed"],mode=mode,clock=clock,
                                 active=o["active_experts"],mean_active=o["mean_active_experts"],max_M=o["max_occupancy"],
                                 A=r["t"]*8,distinct_MiB=o["active_experts"]*12,
                                 direct_weight_visits=r["direct_logical_down_weight_visits"],
                                 **vals,B_over_F=vals["B"]/vals["F"],B_over_D=vals["B"]/vals["D"] if vals["D"] else None,
                                 B_over_P=vals["B"]/vals["P"] if vals["P"] else None,
                                 policy_over_oracle=vals["P"]/min(x for k,x in vals.items() if k!="P" and x) if vals["P"] else None))
    csvout("complete_block.csv",rows)


if __name__=="__main__":
    baselines()
    scaling()
    if (BASE/"raw/confirm.json.gz").exists(): comparison()
