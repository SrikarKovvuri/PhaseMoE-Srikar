"""Read raw trial records without GPU packages. Run from any working directory."""

import csv
import gzip
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
BANK = HERE.parent / "qwen35_validation/results/capture/cases.jsonl"
ROUTES = {
    (r["group"], r["step"], r["layer"]): r["ids"]
    for r in map(json.loads, BANK.read_text().splitlines())
    if r["split"] == "heldout"
}
FAMILIES = {
    "primary": ([(256, 2048, 512)], [32, 64, 8, 7, 6, 4, 3, 2, 1, 9, 12, 16]),
    "dimensions": ([(256, 3072, 1024), (256, 2048, 1024), (256, 3072, 512)], [8, 4, 2]),
    "experts": ([(64, 2048, 1024), (128, 2048, 1024)], [8, 4, 2]),
}


def records(name):
    path = OUT / (name + ".jsonl")
    with gzip.open(str(path) + ".gz", "rt") if not path.exists() else path.open() as f:
        yield from map(json.loads, f)


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def methods(t):
    return (
        ["direct", "native", "sg"]
        + (["builder"] if t <= 8 else [])
        + (["implicit"] if t in (2, 4, 8) else [])
    )


def keys(t):
    return methods(t) + (["single_cta" if t <= 2 else "pairwise"] if t <= 8 else [])


def cases(e, t):
    return (
        (["share0"] if t <= 8 else [])
        + (["share2", "share8"] if 1 < t <= 8 else [])
        + (["trace1", "trace64", "trace128"] if e == 256 and t <= 8 else ["uniform"])
    )


def label(t, e, m):
    return "pairwise" if (8 * t <= 16 and m == 16 or (8 * t) ** 2 <= e + 1) else "single_cta"


def verify_routes(r):
    e, t, j, tag = r["experts"], r["tokens"], r["trial"], r["case"]
    ids = r["ids"]
    assert len(ids) == t and all(
        len(row) == len(set(row)) == 8 and min(row) >= 0 and max(row) < e for row in ids
    )
    active = len(set(sum(ids, [])))
    assert active == r["active"]
    seed = 730000 + e * 10 + t * 10000 + j * 431
    assert seed == r["seed"]
    if tag.startswith("trace"):
        assert ROUTES[j, int(tag[5:]), [0, 19, 39, 9, 29][j]][:t] == ids
    elif tag.startswith("share"):
        common = int(tag[5:])
        assert active == common + t * (8 - common)
        assert len(set.intersection(*map(set, ids))) == common or t == 1
    else:
        g = random.Random(seed)
        assert [g.sample(range(e), 8) for _ in range(t)] == ids


def medians(samples, required, n=7):
    assert len(samples) == n
    for row in samples:
        assert set(row) == required
        assert all(
            len(pair) == 2 and all(math.isfinite(z) and z > 0 for z in pair)
            for pair in row.values()
        )
    return {k: tuple(median(x[k][i] for x in samples) for i in (0, 1)) for k in required}


def verify_errors(row, required):
    assert set(row["checks"]) == required
    for errs in row["checks"].values():
        assert len(errs) == 3
        for l2, peak in errs:
            assert 0 <= l2 < 0.02 and 0 <= peak < 0.03


def process(name, groups, dev):
    probe = name not in FAMILIES
    geometries, tokens = (
        FAMILIES[name]
        if not probe
        else ([(256, 2048, 512)] + ([(256, 3072, 1024)] if name != "probe" else []), [8])
    )
    raw = list(records(name))
    manifest = raw[0]
    assert manifest["kind"] == "manifest" and raw[-1]["kind"] == "complete"
    assert manifest["bank"] == hashlib.sha256(BANK.read_bytes()).hexdigest()
    assert len(manifest["tiles"]) == 6
    chosen = {}
    wanted = {
        (e, h, i, t, tag, j)
        for e, h, i in geometries
        for t in tokens
        for tag in cases(e, t)
        for j in range(5)
    }
    stats = []
    for r in raw[1:-1]:
        e, h, i, t = geo = tuple(r[k] for k in ("experts", "hidden", "width", "tokens"))
        assert (e, h, i) in geometries and t in tokens
        candidates = keys(t) + (["ballot"] if probe else [])
        assert r["mode"] == ("direct" if t * 32 <= e else "native")
        if r["kind"] == "development":
            assert geo not in chosen
            required = {f"{k}/{m}" for k in candidates for m in range(6)}
            v = medians(r["timing"], required)
            verify_errors(r, required)
            c = {k: min(range(6), key=lambda m: v[f"{k}/{m}"][0]) for k in candidates}
            assert c == r["chosen"]
            chosen[geo] = c
            for k in candidates:
                dev.append(
                    dict(
                        run=name,
                        E=e,
                        H=h,
                        I=i,
                        T=t,
                        method=k,
                        tile=c[k],
                        **{f"tile{m}_us": v[f"{k}/{m}"][0] for m in range(6)},
                    )
                )
            continue
        assert r["kind"] == "evaluation"
        tag, j = r["case"], r["trial"]
        wanted.remove((*geo, tag, j))
        verify_routes(r)
        c = chosen[geo]
        if probe:
            c = {**c, **{k + "_cached": c[k] for k in ("direct", "implicit", "ballot")}}
        required = {f"{k}/{m}" for k in c for m in (0, c[k])} | {"free/0"}
        verify_errors(r, required)
        b = medians(r["timing"], required)
        z = medians(r["metadata"], set(candidates) - {"implicit", "ballot"})
        assert r["sg_path"] == label(t, e, 16)
        assert r["sg_tuned"] == label(t, e, manifest["tiles"][c["sg"]][0])
        stats.append(
            (
                len(r["timing"]) * len(b),
                len(b),
                max(v[0] for vs in r["checks"].values() for v in vs),
            )
        )
        for mode in ("matched", "tuned", "alignment"):
            if mode == "alignment":
                v = z
            else:
                v = {k: b[f"{k}/{c[k] if mode == 'tuned' else 0}"] for k in c}
                if mode == "matched":
                    v["free"] = b["free/0"]
            for route in [tag] + (["late"] if tag in ("trace64", "trace128") else []):
                groups[(name, *geo, route, mode)][j].append((r["active"], v))
    assert not wanted and len(chosen) == len(geometries) * len(tokens)
    print(
        name,
        len(stats),
        "evaluation cases",
        sum(x[0] for x in stats),
        "paired-arm measurements",
        sum(x[1] for x in stats),
        "checked graphs",
        max(x[2] for x in stats),
        "max relative L2",
    )


def reduce(groups):
    summary = []
    pairs = []
    for (name, e, h, i, t, tag, mode), trials in sorted(groups.items()):
        assert set(trials) == set(range(5)) and all(
            len(v) == (2 if tag == "late" else 1) for v in trials.values()
        )
        base = dict(run=name, E=e, H=h, I=i, T=t, case=tag, mode=mode)
        active = mean(x[0] for vs in trials.values() for x in vs)
        metric = {
            k: [[mean(x[1][k][idx] for x in trials[j]) for j in range(5)] for idx in range(2)]
            for k in sorted(trials[0][0][1])
        }
        rank = (
            ["native", "sg"] + (["builder"] if "builder" in metric else [])
            if mode == "alignment"
            else methods(t)
        )
        if "ballot" in metric:
            rank = rank + ["ballot", "direct_cached", "implicit_cached", "ballot_cached"]
        latency = {k: median(x[0]) for k, x in metric.items()}
        ordered = sorted(rank, key=lambda k: latency[k])
        best = ordered[0]

        def ratio(a, b, c):
            return [x / y for x, y in zip(metric[a][c], metric[b][c], strict=True)]

        def wins(a, b, margin):
            return sum(
                min(x, y) >= margin for x, y in zip(ratio(a, b, 0), ratio(a, b, 1), strict=True)
            )

        robust = all(wins(other, best, 1.05) == 5 for other in ordered[1:])
        row = dict(
            **base,
            active=active,
            reuse=1 - active / (t * 8),
            stock_rule="direct" if 32 * t <= e else "native",
            lowest_median=best,
            runner=ordered[1],
            decisive=best if robust else "unresolved",
        )
        for k in sorted(metric):
            row[k + "_us"] = latency[k]
            row[k + "_wall_us"] = median(metric[k][1])
        summary.append(row)
        for a in sorted(metric):
            for b in sorted(metric):
                if a == b:
                    continue
                ev, wa = ratio(a, b, 0), ratio(a, b, 1)
                pairs.append(
                    dict(
                        **base,
                        reference=a,
                        candidate=b,
                        event=median(ev),
                        low=min(ev),
                        high=max(ev),
                        wall=median(wa),
                        wall_low=min(wa),
                        wall_high=max(wa),
                        wins=wins(a, b, 1),
                        pass5=wins(a, b, 1.05),
                        us_saved=median(
                            x - y for x, y in zip(metric[a][0], metric[b][0], strict=True)
                        ),
                        **{f"trial{j}": v for j, v in enumerate(ev)},
                    )
                )
    return summary, pairs


def profiles():
    out = []
    for r in records("qwen"):
        if r["kind"] != "profile":
            continue
        for arm, v in r["activity"].items():
            events = sorted(v, key=lambda x: x[1])
            n = 4 if arm == "free" else 6 if arm == "native" else 5
            # Keep only complete replay sequences ending in the final reduction.
            chunk = []
            data = []
            for ev in events:
                chunk.append(ev)
                if "reduce_kernel" in ev[0]:
                    if len(chunk) == n and [a[0] for a in chunk[-4:-1]] == [
                        "fused_moe_kernel",
                        "_act",
                        "fused_moe_kernel",
                    ]:
                        data.append([x[2] for x in chunk])
                    chunk = []
            if len(data) < 2:
                raise ValueError((r["tokens"], r["case"], arm, len(data)))
            stages = [median(a) for a in zip(*data, strict=True)]
            out.append(
                dict(
                    T=r["tokens"],
                    case=r["case"],
                    arm=arm,
                    complete=len(data),
                    events=len(events),
                    kernels=n,
                    prep=sum(stages[:-4]),
                    fc1=stages[-4],
                    act=stages[-3],
                    fc2=stages[-2],
                    reduction=stages[-1],
                )
            )
    for r in out:
        same = [s for s in out if (s["T"], s["case"]) == (r["T"], r["case"])]
        r["activation_spread"] = max(s["act"] for s in same) / min(s["act"] for s in same)
        r["unstable"] = r["activation_spread"] > 1.25
    return out


if __name__ == "__main__":
    import sys

    groups = defaultdict(lambda: defaultdict(list))
    dev = []
    for name in sys.argv[1:] or [*FAMILIES, "probe", "h100", "l40s"]:
        process(name, groups, dev)
    summary, pairs = reduce(groups)
    write("map", summary)
    write("pairwise", pairs)
    write("choices", dev)
    write("activities", profiles())
    print(len(summary), "summary rows", len(pairs), "comparisons")
