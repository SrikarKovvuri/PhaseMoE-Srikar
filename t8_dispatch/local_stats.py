"""Audit the local T8 comparison and reduce graph replays. Python 3.10+, CPU only."""
import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean, median

METHODS = "direct native builder sg implicit ballot stripe_direct stripe_sg stripe singleton".split()
TILES = [[64, 64, 4, 3], [64, 128, 4, 3], [128, 64, 8, 3], [128, 128, 4, 3],
         [64, 64, 2, 3], [64, 128, 2, 3], [32, 128, 2, 3], [128, 64, 4, 4]]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def routes(bank):
    for name, overlap, seed in [("development", 1, 999137), ("unique", 0, 91265), ("same", 8, 931387)]:
        rng = random.Random(seed)
        p = rng.sample(range(256), 256)
        batch = []
        for i in range(8):
            j = overlap + i * (8 - overlap)
            row = p[:overlap] + p[j:j + 8 - overlap]
            rng.shuffle(row)
            batch.append(row)
        yield name, batch
    for r in map(json.loads, bank.read_text().splitlines()):
        if r["split"] == "unseen" and r["step"] in (1, 64, 128) and r["layer"] in (9, 29):
            yield f'g{r["group"]}_l{r["layer"]}_s{r["step"]}', r["ids"]


def audit(path, bank):
    header, dev, freeze, *cases, done = map(json.loads, path.read_text(encoding="utf8").splitlines())
    check(header["kind"] == "start" and not header["smoke"] and header["tiles"] == TILES, "manifest")
    check(hashlib.sha256(bank.read_bytes()).hexdigest() == header["bank"], "routing bank")
    check(freeze["kind"] == "frozen" and done["kind"] == "complete" and len(cases) == 26, "session")
    rng = random.Random(8192)
    chosen = freeze["selected"]
    zero = {m: m + "/0" for m in METHODS}
    errors, timings = [], {}
    for i, ((name, ids), r) in enumerate(zip(routes(bank), [dev, *cases], strict=True)):
        check(r["kind"] == "sample" and r["name"] == name and r["seed"] == 800700 + i, name)
        check(len(ids) == 8 and r["ids"] == ids and name not in timings, name)
        check(all(len(set(x)) == len(x) == 8 and 0 <= min(x) <= max(x) < 256 for x in ids), "routes")
        tags = [f"{m}/{j}" for m in METHODS for j in range(len(TILES))]
        if i:
            tags = [k for k in tags if k in chosen.values() or k.endswith("/0")]
        check(list(r["errors"]) == tags == list(r["exact"]), "graphs")
        samples = r["samples"]
        check(len(samples) == (13 if i else 9), "round count")
        order = list(tags)
        for row in samples:
            rng.shuffle(order)
            check(list(row) == order, "round order")
            check(all(len(v) == 2 and all(0 < x < math.inf for x in v) for v in row.values()), "timing")
        for tag in tags:
            e = r["errors"][tag]
            check(len(e) == 3 and all(0 <= l2 < .02 and 0 <= peak < .03 for l2, peak in e), "errors")
            check(r["exact"][tag] == [True] * 3, f"{name} {tag} differs from direct/0")
            errors.append(e)
        timings[name] = {k: tuple(median(s[k][c] for s in samples) for c in (0, 1)) for k in tags}
        if not i:
            expected = {m: min((k for k in tags if k.startswith(m + "/")),
                               key=lambda k: timings[name][k][0]) for m in METHODS}
            check(expected == chosen, "selection")
    for stage, values in zip(("up", "down", "sum"), zip(*errors), strict=True):
        print(stage, len(errors), "exact vs direct/0. Max rel-L2 and abs", *map(max, zip(*values)))
    print("Frozen choices", chosen)
    return timings, {"matched": zero, "tuned": chosen}


def compare(data, names, ref, alt):
    # Each input gets one paired ratio per clock. Graph launches are repeated measurements.
    out = {}
    ratios = []
    for c, clock in enumerate(("event", "wall")):
        a = [data[n][ref][c] for n in names]
        b = [data[n][alt][c] for n in names]
        q = [x / y for x, y in zip(a, b)]
        ratios.append(q)
        out.update({clock + "_" + k: v for k, v in dict(
            ref_us=mean(a), candidate_us=mean(b), ratio=median(q), low=min(q), high=max(q),
            saved_us=median(x - y for x, y in zip(a, b))).items()})
    paired = [min(x, y) for x, y in zip(*ratios)]
    out.update(wins_both=sum(r > 1 for r in paired), pass105_both=sum(r >= 1.05 for r in paired))
    if names[0].startswith("g"):
        group_ratios = []
        for c, clock in enumerate(("event", "wall")):
            qs = []
            for group in range(4):
                batch = [n for n in names if n.startswith(f"g{group}_")]
                qs.append(sum(data[n][ref][c] for n in batch) / sum(data[n][alt][c] for n in batch))
            group_ratios.append(qs)
            out[clock + "_group_ratios"] = " ".join(f"{q:.6f}" for q in qs)
        both = [min(x, y) for x, y in zip(*group_ratios)]
        out["group_wins_both"] = sum(z > 1 for z in both)
        out["group_pass105_both"] = sum(z >= 1.05 for z in both)
    return out


def reduce(path, bank, dest):
    data, designs = audit(path, bank)
    traces = [n for n in data if n.startswith("g")]
    check(set(traces) == {f"g{g}_l{l}_s{s}" for g in range(4) for l in (9, 29) for s in (1, 64, 128)}, "grid")
    bins = dict(traces=traces, late=[n for n in traces if not n.endswith("_s1")],
                unique=["unique"], same=["same"])
    for suffix in ("_s1", "_s64", "_s128", "_l9_", "_l29_"):
        bins[suffix.strip("_")] = [n for n in traces if suffix.strip("_") in n.split("_")]
    check(all(len(v) == 8 for k, v in bins.items() if k.startswith("s") and k != "same"), "step bins")
    rows, cases = [], []
    for mode, tags in designs.items():
        for n, times in data.items():
            for m, tag in tags.items():
                ev, wall = times[tag]
                cases.append(dict(mode=mode, case=n, method=m, tag=tag, event_us=ev, wall_us=wall))
        for group, names in bins.items():
            for ref, a in tags.items():
                for method, b in tags.items():
                    if a != b:
                        rows.append(dict(mode=mode, subset=group, cases=len(names), reference=ref,
                                         candidate=method, **compare(data, names, a, b)))
    dest.mkdir(parents=True, exist_ok=True)
    for filename, vals in (("local_cases.csv", cases), ("local_pairs.csv", rows)):
        with (dest / filename).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, list(vals[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(vals)
    for mode, tags in designs.items():
        for subset in ("traces", "late", "unique", "same"):
            names = bins[subset]
            best = min(tags, key=lambda k: mean(data[n][tags[k]][0] for n in names))
            ratio = compare(data, names, tags["sg"], tags[best])
            print(mode, subset, "lowest mean event", best, "SG/best",
                  round(ratio["event_ratio"], 5), round(ratio["wall_ratio"], 5))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--bank", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    bank = args.path.resolve().parents[2] / "qwen35_validation/results/capture/cases.jsonl"
    reduce(args.path, args.bank or bank, args.out or args.path.parent)

