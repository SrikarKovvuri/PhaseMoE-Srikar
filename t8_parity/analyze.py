"""Rebuild paired serving, numerical and quality results from archived raw streams."""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from t8_serving.analyze import evaluate, inspect_coverage, table, quality, METRICS
from t8_parity import fixed_stats
from t8_parity.gsm import _hash


def check(condition, message):
    if not condition:
        raise ValueError(message)


def math_rows(report, manifest):
    check(report["manifest_hash"] == _hash(manifest), "Unexpected GSM8K sample")
    check((report["questions"], report["temperature"], report["concurrency"],
           report["enable_thinking"], report["max_tokens"]) == (128, 0., 8, False, 384),
          "Wrong scoring parameters")
    rows = report["requests"]
    check(len(rows) == 128 and len({r["id"] for r in rows}) == 128, "Missing questions")
    for row, ref in zip(rows, manifest["samples"], strict=True):
        check((row["id"], row["gold"]) == (ref["id"], ref["gold"]), "Wrong label")
        expected = not row["error"] and row["finish"] == "stop" and row["prediction"] == row["gold"]
        check(expected == row["correct"], "Inconsistent grading")
    check(sum(r["correct"] for r in rows) == report["correct"], "Inconsistent total")
    return rows


def score_pair(a, b):
    pairs = list(zip(a, b, strict=True))
    check(all(x["id"] == y["id"] and x["input_hash"] == y["input_hash"] for x,y in pairs),
          "Mismatched tokenized prompts")
    gains = sum(y["correct"] and not x["correct"] for x,y in pairs)
    losses = sum(x["correct"] and not y["correct"] for x,y in pairs)
    n = gains + losses
    p = min(1., 2 * sum(comb(n,k) for k in range(min(gains,losses)+1)) / (2**n))
    return dict(left_correct=sum(x["correct"] for x in a), right_correct=sum(x["correct"] for x in b),
                gains=gains, losses=losses, mcnemar_two_sided=p, total=len(a),
                identical=sum(x["tokens"] == y["tokens"] for x,y in pairs),
                left_truncated=sum(x["finish"] == "length" for x in a),
                right_truncated=sum(x["finish"] == "length" for x in b),
                left_unparsed=sum(x["finish"] == "stop" and not x["error"] and x["prediction"] is None for x in a),
                right_unparsed=sum(x["finish"] == "stop" and not x["error"] and x["prediction"] is None for x in b),
                left_errors=sum(x["error"] is not None for x in a),
                right_errors=sum(x["error"] is not None for x in b))


def fixed_score_checks(rows, arm):
    """Test dictionary equality as well as the chosen-token probability."""
    runs = {(r["arm"],r["rep"]): r["sample"]["requests"] for r in rows
            if r["kind"] == "fixed"}
    diffs = []
    for i in range(1,6):
        count = changed = keys_changed = 0
        for x,y in zip(runs["A",i],runs[arm,i],strict=True):
            check(x["tokens"] == y["tokens"], "Replay tokens diverged")
            for l,r in zip(x["logprobs"],y["logprobs"],strict=True):
                count += 1
                changed += (l != r)
                keys_changed += (l.keys() != r.keys())
        check(count == 1024, "Unexpected continuation length")
        diffs.append(dict(rep=i, positions=count, top_scores_changed=changed,
                          top_set_changed=keys_changed))
    return diffs


def analyze(path, out):
    stage = path.stem
    arms = ("A","Y","X") if stage == "serve" else ("Y","A")
    selection = json.loads((HERE/"selection.json").read_text())
    manifest = json.loads((HERE/"gsm_manifest.json").read_text())
    with ZipFile(path) as z:
        report = json.loads(z.read("status.json"))
        print(stage,report)
        rows = [json.loads(line) for line in z.read("raw.jsonl").splitlines()]
        completed = [e["arm"] for e in report["engines"] if e["exit"] == 0]
        check(report["stage"] == stage, "Wrong stage")
        if stage == "serve" and completed == ["A","Y"] and report["code"]:
            # Failure in the optional previous design must not discard the primary pair.
            print("Incomplete X, excluded. See status.json and raw.jsonl for partial results.")
            arms = ("A","Y")
        else:
            check(not report["code"] and completed == list(arms), "Incomplete execution")
        coverage = [dict(stage=stage,**inspect_coverage(z,arm,c)) for arm in arms for c in (8,6,7)]
    checks, samples, metrics, maths, controls = {}, {}, {}, {}, {}
    raw, pairs, stats, scores = [], [], [], []
    errors = [dict(arm="X",kind="incomplete")] if report["code"] else []
    plan, settings = None, None
    for arm in arms:
        records = [r for r in rows if r["arm"] == arm]
        def one(kind):
            item, = (r for r in records if r["kind"] == kind)
            return item
        p = one("plan")
        ready = one("ready")
        one("complete")
        config = {f:ready[f] for f in ("graph","sizes","options")}
        spec = {f:p[f] for f in ("trials","workloads","cohort")}
        if plan is None:
            plan, settings = spec, config
        check(plan == spec and settings == config, "Mismatched trials or engines")
        check(ready["options"]["moe_backend"] == "auto" and
              ready["options"]["enable_trace_replay"] == (stage == "serve"), "Wrong engine flags")
        status = ready["status"]
        check(len(status["backends"]) == 40 and
              set(status["backends"].values()) == {"FlashInferCuteDSLSm90Experts"}, "Wrong backend")
        if arm != "A":
            check(set(status["capture_layers"]) == set(range(40)), "Missed layers")
        if arm == "Y":
            check(status["frozen"] == selection["config"], "Configuration drift")
        for r in records:
            kind = r["kind"]
            if kind in ("timing","prime","repeat","replay"):
                c, i = r["concurrency"], r["rep"]
                task = spec["trials"][str(i)]["decode_c"+str(c)]
                key = (arm,kind,c,i)
                check(key not in samples, "Duplicate stream")
                samples[key] = r["sample"]
                metrics[key] = m = evaluate(r["sample"],task)
                raw.append(dict(stage=stage, cohort=p["cohort"], arm=arm, kind=kind,
                                c=c, rep=i, epoch=r["epoch"], **m))
            elif kind == "quality":
                controls[arm,r["rep"]] = r["sample"]
            elif kind == "math":
                maths[arm] = math_rows(r["report"], manifest)
            elif kind.endswith("_error"):
                errors.append(dict(arm=arm, kind=kind, detail=r["trace"]))
        if arm not in maths:
            errors.append(dict(arm=arm, kind="no_math"))
        checks[arm+"_repeat"] = quality(controls[arm,0], controls[arm,1])
    for a,b in [("A","Y")] + ([("A","X"),("X","Y")] if "X" in arms else []):
        for i in range(2):
            checks[f"{a}_{b}_{i}"] = quality(controls[a,i], controls[b,i])
        if a in maths and b in maths:
            scores.append(dict(stage=stage, label=a+"_"+b, **score_pair(maths[a],maths[b])))
    comparisons = [("A","Y")] + ([("A","X"),("X","Y")] if "X" in arms else [])
    for a,b in comparisons + [(x,x) for x in arms]:
        label = a + "_" + (b if a != b else "repeat")
        for c in ((8,6,7) if a != b else (8,)):
            group = []
            for i in (range(5) if a != b else (0,2,4)):
                left = (a,"timing",c,i)
                right = (b,"timing" if a != b else "repeat",c,i)
                u,v = samples[left], samples[right]
                check(u["request_digest"] == v["request_digest"], "Unpaired requests")
                same = sum(x["output_hash"] == y["output_hash"] for x,y in
                           zip(u["requests"],v["requests"],strict=True))
                row = dict(stage=stage, label=label, c=c, rep=i, matching=same, total=len(u["requests"]))
                for field in METRICS:
                    l,r = metrics[left][field], metrics[right][field]
                    row["left_"+field] = l
                    row["right_"+field] = r
                    # >1 means faster, including for latency.
                    row[field] = r/l if field=="tok_s" else l/r
                group.append(row)
            pairs.extend(group)
            for field in METRICS:
                values = [r[field] for r in group]
                stats.append(dict(stage=stage, label=label, c=c, metric=field, rounds=len(group),
                    left=median(r["left_"+field] for r in group), right=median(r["right_"+field] for r in group),
                    speedup=median(values), minimum=min(values), maximum=max(values),
                    change_pct=100*((median(values) if field=="tok_s" else 1/median(values))-1),
                    wins=sum(v>1 for v in values), matching=sum(r["matching"] for r in group),
                    total=sum(r["total"] for r in group)))
    fixed = []
    if stage == "serve":
        has_fixed = set()
        for arm in arms:
            reps = sorted(r["rep"] for r in rows if r["arm"]==arm and r["kind"]=="fixed")
            if reps == list(range(6)):
                has_fixed.add(arm)
            else:
                errors.append(dict(arm=arm,kind="incomplete_fixed",reps=reps))
        if "A" in has_fixed:
            fixed = list(fixed_stats.analyze(path, ROOT/"t8_serving/results/paired/serving.zip", has_fixed))
            check({f["arm"] for f in fixed} == has_fixed - {"A"}, "Missing fixed probe")
        for record in fixed:
            record["top_scores"] = fixed_score_checks(rows,record["arm"])
    for name,data in (("coverage",coverage),("trials",raw),("pairs",pairs),("summary",stats),("math",scores)):
        table(out/(stage+"_"+name+".csv"), data)
    numerical = dict(quality=checks, fixed=fixed, diagnostic_errors=errors,
                     source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out/(stage+"_diagnostics.json")).write_text(json.dumps(numerical,indent=2)+"\n")
    print("diagnostic errors",errors)
    print("controls", {k:(v["identical_responses"],v["max_abs_logprob"]) for k,v in checks.items()})
    for item in scores:
        print(item)
    for f in fixed:
        print("fixed",f["arm"],f["gap_ratio"],f["paired"][0])
    for r in stats:
        if r["metric"] == "tok_s" or r["metric"] in ("itl_p95_ms","ttft_p95_ms") and r["label"]=="A_Y":
            print(r["label"],r["c"],r["metric"], *(round(r[f],4) for f in
                  ("left","right","change_pct","minimum","maximum")), r["wins"],r["matching"],r["total"])
    return maths


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args = parser.parse_args()
    first = analyze(args.out/"serve.zip",args.out)
    if (args.out/"repeat.zip").exists():
        second = analyze(args.out/"repeat.zip",args.out)
        table(args.out/"math_retest.csv", [dict(label=a+"_across_runs", **score_pair(first[a],second[a]))
               for a in ("A","Y") if a in first and a in second])
