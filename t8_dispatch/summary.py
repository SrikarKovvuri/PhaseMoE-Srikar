"""Validate real-block archives, summarize paired case medians and preserve every tail."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median

CLOCKS = ("event", "wall")


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(path):
    with gzip.open(path, "rt") as stream:
        records = [json.loads(line) for line in stream]
    route_file = Path(__file__).resolve().parents[1]/"qwen35_validation/results/capture/cases.jsonl"
    routes = {(c["split"],c["group"],c["step"],c["layer"]): c
              for c in map(json.loads,route_file.read_text().splitlines())}
    prefix = path.name.split(".")[0]
    print(prefix, Counter(r["kind"] for r in records))
    for r in records:
        if r["kind"] in ("unsupported", "unsupported_tile"):
            print(r.get("key",r.get("tile")), r["trace"][-450:])
        if r["kind"] == "factory":
            print(r["info"]["layer"], r["info"]["automatic"]["backend"], r["stock"])
    local_reference = prefix in ("l40s_local_reference","l40s_frozen")
    controls = []
    for rec in records:
        if rec["kind"] not in ("fixed","diagnostic"):
            continue
        d = rec["data"]
        assert d["routed_only"] and d["passed"]
        if rec["kind"]=="fixed":
            assert d["ids"]==routes["unseen",rec["group"],rec["step"],d["layer"]]["ids"]
        for name, ck in d["checks"].items():
            assert ck["ordered_ids_exact"] and ck["probabilities_exact"] and all(ck.get("fc_exact",[]))
            vals = d["timing"]["samples_us"][name+"/graph"]
            controls.append(dict(label=rec.get("label","captured"), layer=d["layer"],
                step=rec.get("step"), active=d["active"], arm=name,
                event=median(vals["event"]), wall=median(vals["wall"]), passed=d["passed"]))
    if controls:
        save(path.parent/(prefix+"_controls.csv"),controls)
    if prefix=="l40s":
        tests = [r["data"] for r in records if r["kind"]=="test"]
        print("Cross-device replay failed on unchanged stock. No valid tuned comparison.")
        print(Counter((d["checks"]["A"]["capture"]["ordered_ids_exact"],
                      d["checks"]["A"]["capture"]["probabilities_close"],
                      d["checks"]["A"]["capture"]["output"]["passed"]) for d in tests))
        return
    freezes = [r for r in records if r["kind"]=="freeze"]
    if not freezes:
        return
    freeze, = freezes
    if prefix=="l40s_frozen":
        source=path.with_name("l40s_local_reference.jsonl.gz")
        assert freeze["prior"]==hashlib.sha256(source.read_bytes()).hexdigest()
        with gzip.open(source,"rt") as f:
            tune=[r for r in map(json.loads,f) if r["kind"]=="tune"]
        assert len(tune)==21 and all(r["data"]["passed"] and r["split"]=="dev" for r in tune)
        assert len(freeze["tiles"])==7 and all(freeze["choices"][k]==freeze["tiles"][min(scores)[1]]
                                              for k,scores in freeze["scores"].items())
    if prefix=="h100_repeat":
        assert freeze["prior"]==hashlib.sha256(path.with_name("h100.jsonl.gz").read_bytes()).hexdigest()
        with gzip.open(path.with_name("h100.jsonl.gz"),"rt") as source:
            original = [json.loads(line) for line in source]
        assert freeze["choices"] == next(r["choices"] for r in original if r["kind"]=="freeze")
        assert not ({r["data"]["x_sha256"] for r in original if r["kind"]=="test"} &
                    {r["data"]["x_sha256"] for r in records if r["kind"]=="test"})
    groups = set()
    keys = set()
    rows = []
    train = set()
    arms = None
    failures = Counter()
    counts = Counter()
    for r in records:
        if r["kind"] in ("tune", "probe"):
            train.add((r["split"], r["group"]))
        if r["kind"] != "test":
            continue
        d = r["data"]
        assert r["epoch"] > freeze["epoch"] and not d["synthetic"] and not d["routed_only"]
        key = (r["split"], r["group"], r["step"], d["layer"])
        assert key not in keys and key[:2] not in train
        assert routes[key]["sha256"] == r["capture_hash"]
        if not local_reference:
            assert d["ids"]==routes[key]["ids"]
        keys.add(key)
        groups.add(r["group"])
        assert d["t"] == 8 and len(d["ids"]) == 8
        assert all(len(set(seq)) == len(seq) == 8 and min(seq)>=0 and max(seq)<256 for seq in d["ids"])
        if arms is None:
            arms = d["specs"]
        assert arms == d["specs"]
        assert len(d["timing"]["orders"]) == d["rounds"]
        assert all(sorted(order)==sorted(a+"/graph" for a in arms) for order in d["timing"]["orders"])
        assert d["dispatch"]["N"]["tile"] == d["dispatch"]["Cm"]["tile"]
        assert d["dispatch"]["N"]["path"] == "direct" and d["dispatch"]["Cm"]["path"] == "grouped"
        for a, choice in freeze["choices"].items():
            assert d["dispatch"][a]["tile"] == choice
        if "patch" in arms:
            assert d["dispatch"]["patch"]["tile"]==d["dispatch"]["N"]["tile"]
            arm = d["dispatch"]["patch"]
            assert arm["guard_active"] and arm["path"] == "grouped"
            counts["guard"] += arm["guard_active"]
        row = dict(group=r["group"], step=r["step"], layer=d["layer"], active=d["active"],
                   overlap=d["overlap"], passed=d["passed"])
        for a in arms:
            check = d["checks"][a]
            if local_reference:
                assert check["output"]["bitwise"] and check["probabilities_exact"]
                assert "including_h100_capture" in check
            if not check["passed"]:
                failures[a] += 1
            counts["checks"] += 1
            counts["fc_exact"] += sum(check.get("fc_exact",[]))
            counts["fc"] += len(check.get("fc_exact",[]))
            counts["id"] += check["ordered_ids_exact"]
            counts["capture"] += check["capture"]["ordered_ids_exact"]
            counts["prob"] += check["probabilities_exact"]
            for clock in CLOCKS:
                vals = d["timing"]["samples_us"][a+"/graph"][clock]
                assert len(vals)==d["rounds"] and min(vals)>0
                row[a+"_"+clock] = median(vals)
        rows.append(row)
    if not rows:
        return
    if records[-1]["kind"]=="complete":
        expected = {(g, s, l) for g in range(5 if prefix=="h100_repeat" else 4)
                    for s in (1,16,64,128) for l in (0,9,19,29,39)}
        assert {(g,s,l) for _,g,s,l in keys}==expected
    print("checks", counts, "failed", failures)
    save(path.parent/(prefix+"_cases.csv"),rows)
    summary = []
    splits = {"all":rows, "late":[r for r in rows if r["step"] != 1]}
    for dim in ("layer","step","group"):
        for x in sorted({r[dim] for r in rows}):
            splits[dim+str(x)] = [r for r in rows if r[dim]==x]
    for label, subset in splits.items():
        if not subset:
            continue
        for a in arms:
            pair = dict(scope=label, cases=len(subset),arm=a)
            for clock in CLOCKS:
                col = a+"_"+clock
                avg = mean(r[col] for r in subset)
                pair[clock] = avg
                for ref in ("A", "N", "B", "C", "D", "E", "sg"):
                    if ref not in arms:
                        continue
                    base = ref+"_"+clock
                    pair[base] = mean(r[base] for r in subset)/avg
                    pair[base+"_wins"] = sum(r[col]<r[base] for r in subset)
            summary.append(pair)
    save(path.parent/(prefix+"_summary.csv"),summary)
    for r in sorted((s for s in summary if s["scope"]=="all"),key=lambda r:r["event"]):
        a = r["arm"]
        print(f"{a:16} {r['event']:7.2f} {r['wall']:7.2f}   A {r['A_event']:.4f}x   N {r['N_event']:.4f}x   wins vs A {r['A_event_wins']}/{len(rows)}")
    assert not failures and counts["id"] == counts["checks"] == counts["prob"]
    if not local_reference:
        assert counts["id"] == counts["capture"]
    else:
        assert counts["guard"] == len(rows)
        if records[-1]["kind"]=="complete":
            assert sum(r["kind"]=="fixed" for r in records)==20
    assert counts["fc"] == counts["fc_exact"]
    if records[-1]["kind"] != "complete":
        print("Incomplete, interpret observed cases only.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+", type=Path)
    for path in p.parse_args().inputs:
        summarize(path)

