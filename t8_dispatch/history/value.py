"""Read archived PhaseMoE graph, routing and request records with Python 3.10+."""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

MAIN = (0, 9, 19, 29, 39)
STEPS = (1, 16, 64, 128)
ARMS = ("N", "Bm", "Cm", "Dm", "Em", "B", "C", "D", "E", "A")
PAIRS = [("N", k) for k in ARMS[1:]] + [
    ("Bm", "Cm"), ("Cm", "Dm"), ("Dm", "Em"), ("B", "C"), ("C", "D"), ("D", "E"),
    ("B", "D"), ("B", "E"), ("A", "C"), ("A", "D"), ("A", "E"),
]
CLOCKS = ("event", "wall")


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as fp:
        return json.load(fp)


def write(path, records):
    with path.open("w", newline="", encoding="utf8") as fp:
        w = csv.DictWriter(fp, list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def pct(values, p=0.95):
    v = sorted(values)
    j = (len(v) - 1) * p
    n = int(j)
    return v[n] + (j - n) * (v[math.ceil(j)] - v[n])


def parse_case(r, names):
    x = r["timing"]
    orders = x["orders"]
    keys = sorted(x["samples_us"])
    check(all(sorted(order) == keys for order in orders), "incomplete order")
    data = {}
    for arm in names:
        for clock in CLOCKS:
            samples = x["samples_us"][arm + "/graph"][clock]
            check(len(samples) == len(orders) and all(0 < v < math.inf for v in samples), "sample")
            data[arm, clock] = median(samples)
            data[arm, clock, "p95"] = pct(samples)
    return data


def load_qwen(root, cohort, n):
    rows = []
    for file in sorted((root / "block" / cohort / "natural").glob("*.json.gz")):
        r = read(file)
        if r["layer"] not in MAIN:
            continue
        check(r["t"] == 8 and r["width"] == 512 and not r["synthetic"] and not r["routed_only"], "scope")
        check(len(set(r["source"])) == 8 and len(r["ids"]) == 8, "sources")
        check(all(len(set(row)) == len(row) == 8 for row in r["ids"]), "topk")
        check(len(set(sum(r["ids"], []))) == r["active"], "active")
        check(r["rounds"] == len(r["timing"]["orders"]) == 35 and r["passed"], "rounds")
        check(set(r["checks"]) == set(ARMS), "arms")
        check(all(c["passed"] and c["ordered_ids_exact"] and c["shared_exact"] and c["probabilities_close"]
                  for c in r["checks"].values()), "correctness")
        d = r["dispatch"]
        check(d["N"]["path"] == "direct" and d["A"]["compute"] == "FlashInferCuteDSLSm90Experts", "backend")
        for key, path in zip("BCDE", ("direct", "grouped", "builder", "owner")):
            for k in (key, key + "m"):
                check(d[k]["active"] and d[k]["path"] == path, "dispatch")
            check(d[key + "m"]["tile"] == d["N"]["tile"], "matched case")
        cfg = d["N"]["tile"]
        check([cfg[k] for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "num_warps", "num_stages")]
              == [16, 128, 128, 8, 3], "shipped tile")
        rows.append(dict(layer=r["layer"], step=r["step"], group=r["group"], dup=64-r["active"],
                         data=parse_case(r, ARMS)))
    check(sorted((r["group"], r["step"], r["layer"]) for r in rows)
          == sorted((g, step, layer) for g in range(n) for step in STEPS for layer in MAIN), "coverage")
    return rows


def summary(rows, a, b):
    groups = sorted({r["group"] for r in rows})
    d = dict(reference=a, candidate=b, cases=len(rows), groups=len(groups),
             mean_duplicates=mean(r["dup"] for r in rows), min_duplicates=min(r["dup"] for r in rows))
    ratios = []
    for clock in CLOCKS:
        base = [r["data"][a, clock] for r in rows]
        candidate = [r["data"][b, clock] for r in rows]
        sums = defaultdict(lambda: [0., 0.])
        for r, x, y in zip(rows, base, candidate, strict=True):
            sums[r["group"]][0] += x
            sums[r["group"]][1] += y
        ratios.append([sums[g][0] / sums[g][1] for g in groups])
        # Higher is better. P95 across case medians and mean within-case P95 are separate summaries.
        relative = [x / y for x, y in zip(base, candidate, strict=True)]
        worst = rows[relative.index(min(relative))]
        fields = dict(
            base_us=mean(base), candidate_us=mean(candidate),
            speedup=mean(base) / mean(candidate), saved_us=mean(base) - mean(candidate),
            min_group=min(ratios[-1]), max_group=max(ratios[-1]),
            regressions=sum(k < 1 for k in relative),
            over2pct_slower=sum(k < (1 / 1.02) for k in relative),
            worst=min(relative), worst_layer=worst["layer"], worst_step=worst["step"], worst_group=worst["group"],
            worst_dup=worst["dup"], case_p95_base_us=pct(base), case_p95_candidate_us=pct(candidate),
            case_p95_ratio=pct(base) / pct(candidate),
            mean_within_case_p95_ratio=mean(r["data"][a, clock, "p95"] for r in rows)
                                       / mean(r["data"][b, clock, "p95"] for r in rows),
        )
        d.update({clock + "_" + k: v for k, v in fields.items()})
    pairs = list(zip(*ratios, strict=True))
    d.update(groups_faster_both=sum(min(z) > 1 for z in pairs),
             groups_pass_105_both=sum(min(z) >= 1.05 for z in pairs),
             all_pass_105_both=all(min(z) >= 1.05 for z in pairs))
    return d


def capture(root, cohort, n):
    distributions = defaultdict(list)
    for g in range(n):
        raw = read(root / "capture" / f"{cohort}_g{g}.raw.json.gz")
        observations = [r for r in raw["rows"] if r["phase"] == "decode"]
        check(sorted((r["layer"], r["step"]) for r in observations) ==
              sorted((l, s) for l in range(40) for s in range(1, 129)), "routing grid")
        for r in observations:
            check(r["executed"] == r["live"] == 8 and r["shared"] == 64 - r["active"], "route")
            for subset in ("all", "layer" + str(r["layer"])):
                distributions[subset].append(r["shared"])
    return [dict(cohort=cohort, subset=k, calls=len(v), mean_duplicates=mean(v), zero=sum(x == 0 for x in v),
                 at_most_four=sum(x <= 4 for x in v), at_most_eight=sum(x <= 8 for x in v))
            for k, v in distributions.items()]


def disjoint(repo, root):
    # Three distinct boundaries: Qwen learned rows regrouped, and first/repeat synthetic banks.
    real = []
    for p in (root / "block/controls").glob("replay*.json.gz"):
        for r in read(p):
            if r["family"] != "partition" or r["active"] != 64:
                continue
            check(r["route"] == "low_overlap" and r["passed"] and r["routed_only"], "partition")
            check(len(set(sum(r["ids"], []))) == 64 and r["width"] == 512, "disjoint")
            real.append(dict(layer=r["layer"], step=r["step"], group=(r["layer"], r["step"]),
                             dup=0, data=parse_case(r, "ABCDE")))
    check(len(real) == 10, "disjoint count")
    out = []
    for candidate in "CDE":
        out.append(dict(gpu="H100", source="Qwen_rebatched_routed_only", width=512, matched_tile=False,
                        **summary(real, "B", candidate)))
    for gpu in ("h100", "l40s"):
        for run in ("kernel", "replicate"):
            path = repo / "cross_hardware_validation/results" / gpu / run / "raw"
            raw = read(path / ("e256_t8.json.gz" if run == "kernel" else "e256_disjoint.json.gz"))
            controls = []
            for r in raw:
                if r["family"] != "disjoint":
                    continue
                names = ("A", "Bm", "Cm", "Dm")
                check(len(set(sum(r["ids"][0], []))) == 64, "disjoint synthetic")
                check(r["path"]["path"] == "direct", "reference")
                for arm in names:
                    check(r["specs"][arm][1] == r["specs"]["A"][1], "tile")
                    check(all(c["passed"] for c in r["checks"][arm]), "correctness")
                controls.append(dict(layer=r["layer"], step="", group=r["group"], dup=0, data=parse_case(r, names)))
            check(len(controls) == (3 if run == "kernel" else 5), "disjoint seeds")
            for candidate in names[1:]:
                out.append(dict(gpu=gpu.upper(), source="phase2_" + run, width=1024, matched_tile=True,
                                **summary(controls, "A", candidate)))
    return out

def client(r):
    requests = r["requests"]
    gaps, first, final = [], [], []
    for req in requests:
        t = req["arrivals_ms"]
        check(req["finish"] == "length" and not req["error"] and len(t) == req["expected"], "finish")
        check(t == sorted(t) and t[0] > 0 and t[-1] <= req["e2e_ms"], "stream")
        first.append(t[0])
        gaps.extend(y - x for x, y in zip(t, t[1:]))
        final.append(req["e2e_ms"])
    m = dict(tok_s=sum(q["expected"] for q in requests) / r["seconds"],
             ttft_p95_ms=pct(first), itl_p95_ms=pct(gaps), e2e_p95_ms=pct(final))
    check(all(math.isclose(r["metrics"][k], v, rel_tol=1e-8) for k, v in m.items()), "cached metric")
    return m


def serving(root):
    out = []
    for experiment, reps, variants in (("screen", 1, "ABCDE"), ("confirm", 5, "ABD"), ("recheck", 5, "ABDE")):
        records = {}
        for variant in variants:
            for rep in range(reps):
                r = read(root / "serving" / experiment / "raw" / f"{variant}_decode_c8_{rep}.json.gz")
                check((r["variant"], r["repetition"], r["concurrency"], r["family"]) ==
                      (variant, rep, 8, "decode"), "trial metadata")
                r["recomputed"] = client(r)
                records[variant, rep] = r
        for a, b in [(a, b) for a in "AB" for b in variants[2:]] + ([("D", "E")] if "E" in variants else []):
            hashes, metrics = [], defaultdict(list)
            for rep in range(reps):
                x, y = records[a, rep], records[b, rep]
                check(x["request_digest"] == y["request_digest"], "input mismatch")
                first, second = ({r["id"]: r for r in q["requests"]} for q in (x, y))
                check(first.keys() == second.keys() and len(first) == len(x["requests"]), "requests")
                hashes.extend(first[k]["output_hash"] == second[k]["output_hash"] for k in first)
                for k in x["recomputed"]:
                    metrics[k].append((x["recomputed"][k], y["recomputed"][k]))
            row = dict(experiment=experiment, reference=a, candidate=b, repetitions=reps,
                       hash_differences=hashes.count(False), requests=len(hashes))
            for k, data in metrics.items():
                ratios = [y / x if k == "tok_s" else x / y for x, y in data]
                row.update({k + "_base": mean(x for x, _ in data), k + "_candidate": mean(y for _, y in data),
                            k + "_ratio": median(ratios), k + "_min": min(ratios), k + "_max": max(ratios),
                            k + "_wins": sum(v > 1 for v in ratios)})
            out.append(row)
    return out


def main(repo, folder):
    root = repo / "qwen35_validation/results"
    folder.mkdir(parents=True, exist_ok=True)
    overall, slices, capture_rows, individual = [], [], [], []
    for cohort, n in (("heldout", 5), ("unseen", 4)):
        rows = load_qwen(root, cohort, n)
        capture_rows.extend(capture(root, cohort, n))
        for a, b in PAIRS:
            overall.append(dict(cohort=cohort, **summary(rows, a, b)))
        for r in rows:
            rec = dict(cohort=cohort, group=r["group"], layer=r["layer"], step=r["step"], duplicates=r["dup"])
            for arm in ARMS:
                for clk in CLOCKS:
                    rec[f"{arm}_{clk}_median_us"] = r["data"][arm, clk]
                    rec[f"{arm}_{clk}_p95_us"] = r["data"][arm, clk, "p95"]
            individual.append(rec)
        cuts = defaultdict(list)
        for r in rows:
            l, s, d = r["layer"], r["step"], r["dup"]
            cuts["layer", str(l)].append(r)
            cuts["step", str(s)].append(r)
            cuts["layer_step", f"{l}_{s}"].append(r)
            cuts["duplicates", "1-4" if d <= 4 else "5-8" if d <= 8 else "9-16" if d <= 16 else "17+"].append(r)
            if s > 1:
                cuts["position", "exclude_first"].append(r)
                cuts["late_layer", str(l)].append(r)
            if s >= 64:
                cuts["position", "64_and_128"].append(r)
        for (cut, name), cases in sorted(cuts.items()):
            for arm in ("B", "Cm", "Dm", "Em", "C", "D", "E"):
                slices.append(dict(cohort=cohort, cut=cut, value=name, **summary(cases, "N", arm)))
    for f, data in (("overall", overall), ("slices", slices), ("case_times", individual),
                    ("route_frequency", capture_rows), ("disjoint", disjoint(repo, root)),
                    ("serving", serving(root))):
        write(folder / (f + ".csv"), data)
        print(f, len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    main(args.repo, args.out)

