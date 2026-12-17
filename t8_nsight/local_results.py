"""Audit the local 4060 captures, independently of PyTorch, CUDA and Nsight."""
import json
from statistics import median

from t8_nsight.analyze import OUT, check, write
from t8_nsight.local import cases, parse_csv

ROOT = OUT / "compute"


def summarize():
    counts = {int(c["name"]): c["ids_sha256"] for c in cases()}
    counters = []
    for trial in (1, 2, 3):
        path = ROOT / f"trial{trial}"
        log = (path/"target.log").read_text()
        checks = [json.loads(s) for s in log.splitlines() if s.startswith("{")]
        check("4060 Laptop" in checks[0]["device"] and "All six local comparisons passed" in log,
              "missing reference checks")
        check(len(checks)==7 and log.count("==PROF== Profiling")==18, "incomplete trace")
        nodes = parse_csv(path, reverse=trial==2)
        for i, row in enumerate(checks[1:]):
            n, arm = row["active"], row["arm"]
            check(row["ids_sha256"]==counts[n] and row["rel_l2"]<0.015, "bad input or output")
            for node in nodes[i*3:i*3+3]:
                check((node["active"],node["arm"])==(n,arm), "order mismatch")
                check(all(x is not None for x in node.values()), "missing counter")
                counters.append(dict(trial=trial, **node))

    latencies = []
    for r in map(json.loads,(ROOT/"timing.jsonl").read_text().splitlines()):
        n, trial = r["active"], r["trial"]+1
        s = r["stats"]
        check(r["exact"] and len(s["orders"])==71 and
              all(sorted(x)==["D/graph","Y/graph"] for x in s["orders"]), "unpaired round")
        for clock in ("event", "wall"):
            d,y = [s["samples_us"][a+"/graph"][clock] for a in ("D","Y")]
            check(len(d)==len(y)==71 and min(d+y)>0, "bad latency")
            latencies.append(dict(active=n, trial=trial, clock=clock, direct_us=median(d),
                grouped_us=median(y), speedup=median(d)/median(y),
                grouped_wins=sum(a>b for a,b in zip(d,y))))
    check(len(latencies)==18 and len(counters)==54, "incomplete measurements")
    summary = []
    for n in sorted(counts):
        values = dict(active=n)
        for field, label, scale in [("read_B","read_MB",1e6), ("instructions","inst",1)]:
            changes = []
            totals = {}
            for trial in (1,2,3):
                for arm in ("D","Y"):
                    rows = [r for r in counters if (r["active"],r["trial"],r["arm"])==(n,trial,arm)
                            and r["stage"] in ("fc1","fc2")]
                    check(len(rows)==2, "missing projection")
                    totals.setdefault(arm,[]).append(sum(r[field] for r in rows)/scale)
                changes.append(100*(totals["Y"][-1]/totals["D"][-1]-1))
            for arm in totals:
                values[arm+"_"+label]=median(totals[arm])
            for f in (min,median,max):
                values[label+"_change_pct_"+f.__name__]=f(changes)
        for clock in ("event","wall"):
            rows=[r for r in latencies if r["active"]==n and r["clock"]==clock]
            check(sorted(r["trial"] for r in rows)==[1,2,3], "missing trial")
            for f in (min,median,max):
                values[clock+"_speedup_"+f.__name__]=f(r["speedup"] for r in rows)
            values[clock+"_wins"]=sum(r["grouped_wins"] for r in rows)
        summary.append(values)
    return counters, latencies, summary


if __name__ == "__main__":
    for filename, rows in zip(("kernels.csv","trials.csv","summary.csv"),summarize()):
        write(ROOT/filename, rows)
