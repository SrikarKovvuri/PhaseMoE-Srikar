"""Audit the paper's numerical comparisons without rerunning any benchmark."""
import csv
import json
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
P = "t8_parity/results/"
Q = "qwen35_validation/results/comparison/"


def read(path, **criteria):
    with (ROOT / path).open(newline="", encoding="utf-8") as handle:
        return [r for r in csv.DictReader(handle)
                if all(r[k] == str(v) for k, v in criteria.items())]


def one(path, **criteria):
    row, = read(path, **criteria)
    return row


def check(expected, observed, digits=3):
    assert round(observed, digits) == expected, (observed, expected)


def early():
    data = json.loads((ROOT/"investigation/raw_results/controlled-ablations.json").read_text())
    for t, baseline, test, ratio in [
        (8, "down_grouped", "down_gemv_unfused", .982),
        (512, "down_grouped", "down_gemv_unfused", .055),
        (512, "down_combine_gemv_separate", "down_combine_fused", 1.012),
    ]:
        samples = [r["timing"]["strategies"] for r in data["rows"]
                   if r["tokens"] == t and r["workload"] == "balanced"]
        assert len(samples) == 3
        check(ratio, median(s[baseline]["event"]["median_ms"] /
                            s[test]["event"]["median_ms"] for s in samples))
    graph = dict(mode="graph", clock="event")
    check(.940, float(one("retest_vllm/06_buckets/fixed_mix.csv",
                          contrast="A_C/N0/NX", **graph)["ratio"]))
    check(1.005, float(one("retest_vllm/04_persistent/results/fixed_mix.csv",
                           base="strongest", candidate="tuned/FX", **graph)["ratio"]))
    for name, stock, builder, ratio in [
        ("stage/special_builder", 69.05, 35.29, 1.956),
        ("fixed/standalone", 1926.63, 1880.85, 1.024),
    ]:
        r = one("retest_vllm/05_metadata/fixed_mix.csv", contrast=name, **graph)
        assert int(r["cases"]) == 30 and r["valid"] == "True"
        a,b = (float(r[k+"_total_us"])/30 for k in ("baseline", "candidate"))
        check(stock, a, 2)
        check(builder, b, 2)
        check(ratio, a/b)


def blocks():
    for pos, pct in [(1,53.45), (128,13.06)]:
        r = one(Q+"routing_position.csv", split="heldout", decode_step=pos)
        check(pct, float(r["repeat_fraction"])*100, 2)
    for label, pct in [("primary",1.80), ("unseen",2.34)]:
        r = one(Q+"blocks.csv", label=label)
        check(pct, (float(r["A_event"])/float(r["E_event"])-1)*100, 2)
    for suffix, ratio in [("",1.057), ("_repeat",1.062)]:
        r = one("t8_dispatch/results/h100"+suffix+"_summary.csv", scope="all", arm="stripe")
        check(ratio, float(r["A_event"]))
    data = read(P+"blocks.csv")
    assert len({(r["split"],r["group"],r["layer"],r["step"]) for r in data}) == len(data) == 180
    assert all(r["Y_exact"] == r["A2_exact"] == "True" and r["X_exact"] == "False" for r in data)
    for clock, ratio in [("event",1.098), ("wall",1.088)]:
        x,y = [[float(r[arm+"_"+clock]) for r in data] for arm in ("A","Y")]
        check(ratio, mean(x)/mean(y))
        assert all(a/b > 1.05 for a,b in zip(x,y))
    with ZipFile(ROOT/P/"blocks.zip") as z:
        records = (json.loads(line) for line in z.open("raw.jsonl"))
        tests = [r["results"]["Y"] for r in records
                 if r["kind"] == "stages" and "Y" in r["results"]]
    entries = [r[k] for r in tests for k in ("mid","down","routed")]
    assert len(tests) == 20 and sum(x["elements"] for x in entries) == 3604480
    assert all(x["different"] == 0 for x in entries)
    for u,saved in [(62,-.384),(54,14.048),(19,52.032)]:
        t = {r["arm"]:float(r["median_us"]) for r in
             read("t8_nsight/results/latency.csv", mode="full", active=u, clock="event")}
        check(saved,t["D"]-t["Y"])


def serving():
    for name,matches,deltas in [("serve",113,[7.91,-6.98,-7.14,-8.73]),
                                ("repeat",125,[5.17,-6.38,-4.73,14.68])]:
        data = read(P+name+"_pairs.csv", label="A_Y", c=8)
        assert len(data) == 5 and sum(int(r["matching"]) for r in data) == matches
        assert sum(int(r["total"]) for r in data) == 160
        for metric,delta in zip(("tok_s","itl_p95_ms","e2e_p95_ms","ttft_p95_ms"),deltas):
            ratios = [float(r["right_"+metric])/float(r["left_"+metric]) for r in data]
            check(delta, 100*(median(ratios)-1), 2)
        result = one(P+name+"_math.csv", label="A_Y")
        assert result["left_correct"] == result["right_correct"] == "81"
        assert result["identical"] == result["total"] == "128"
        diag = json.loads((ROOT/P/(name+"_diagnostics.json")).read_text())
        assert all(diag["quality"][f"A_Y_{i}"]["identical_responses"] == 8 for i in [0,1])
        if name == "serve":
            scores, = [r["top_scores"] for r in diag["fixed"] if r["arm"] == "Y"]
            assert len(scores) == 5
            assert all(x["positions"] == 1024 and not x["top_scores_changed"] for x in scores)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that assertions are enabled.")
    for audit in (early,blocks,serving):
        audit()
        print(audit.__name__, "OK")
