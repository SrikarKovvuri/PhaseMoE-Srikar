"""CPU experiment design: no prompt or performance data from confirmation for tuning."""

import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from .patch import supports

PRIMARY = (0, 9, 19, 29, 39)
SWEEP = (8, 4, 6, 7, 9, 1, 2, 3, 12, 16, 32, 64)
CLOCKS = ("event", "wall")


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    if path.suffix == ".gz":
        with gzip.open(tmp, "wt", compresslevel=2) as out:
            json.dump(obj, out, separators=(",", ":"), allow_nan=False)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def load_cases(states: Path):
    rows = []
    for line in (Path(states) / "index.jsonl").read_text().splitlines():
        item = json.loads(line)
        item["file"] = Path(states) / item["file"]
        rows.append(item)
    keys = {(r["split"], r["layer"], r["group"], r["step"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Captured a duplicate case")
    return rows


def occupancy(ids):
    if not ids or any(
        len(row) != 8 or len(set(row)) != 8 or min(row) < 0 or max(row) >= 256 for row in ids
    ):
        raise ValueError("Expected eight distinct live Qwen routes per token")
    counts = Counter(i for row in ids for i in row)
    n = len(ids) * 8
    return dict(
        active=len(counts),
        assignments=n,
        maximum=max(counts.values()),
        histogram=dict(sorted(Counter(counts.get(i, 0) for i in range(256)).items())),
        overlap=(n - len(counts)) / n,
        uniform_prediction=1 - 256 * (1 - (1 - 8 / 256) ** len(ids)) / n,
    )


def useful_tiles(occ, path, tile, width):
    if tile is None:
        return None  # No inferred Triton geometry for a non-Triton backend.
    m, n = tile["BLOCK_SIZE_M"], tile["BLOCK_SIZE_N"]
    grouped = sum(math.ceil(int(k) / m) * v for k, v in occ["histogram"].items())
    useful = occ["assignments"] if path == "direct" else grouped
    return dict(
        row_tiles=useful,
        grouped_rows=grouped,
        direct_rows=occ["assignments"],
        fc1=useful * math.ceil(width * 2 / n),
        fc2=useful * math.ceil(2048 / n),
    )


def layers(rows):
    overlap = defaultdict(list)
    for r in rows:
        if r["split"] == "dev":
            overlap[r["layer"]].append(occupancy(r["ids"])["overlap"])
    if set(overlap) != set(range(40)):
        raise ValueError("Missing one or more development layers")
    means = {k: mean(v) for k, v in overlap.items()}
    order = sorted(means, key=lambda k: (means[k], k))
    picks = dict(low=order[0], median=order[len(order) // 2], high=order[-1])
    return dict(
        development_overlap=means,
        representatives=picks,
        timed=list(dict.fromkeys((*PRIMARY, *picks.values()))),
    )


def catalog(t=8, width=512):
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import try_get_optimal_moe_config

    default = dict(
        try_get_optimal_moe_config((256, width * 2, 2048), (256, 2048, width), 8, None, t)
    )
    result = [default]
    for m, n, k, w, s in [
        (16, 64, 128, 4, 4),
        (16, 64, 128, 4, 3),
        (16, 128, 64, 8, 3),
        (16, 64, 64, 4, 2),
        (16, 128, 128, 4, 3),
        (32, 64, 64, 4, 2),
        (16, 32, 64, 4, 3),
    ]:
        cfg = dict(
            BLOCK_SIZE_M=m,
            BLOCK_SIZE_N=n,
            BLOCK_SIZE_K=k,
            GROUP_SIZE_M=1,
            num_warps=w,
            num_stages=s,
        )
        if cfg not in result:
            result.append(cfg)
    return result


def frozen_specs(selection):
    return {"A": ("A", None), **{k: (k, selection["configs"][k]) for k in "BCDE"}}


def matched_specs(tile):
    return {"A": ("A", None), **{k: (k, tile) for k in "BCDE"}}


def grid_specs(tiles):
    return {
        "A": ("A", None),
        **{f"{arm}{i}": (arm, tile) for i, tile in enumerate(tiles) for arm in "BCDE"},
    }


def center(row, arm, clock):
    return median(row["timing"]["samples_us"][arm + "/graph"][clock])


def score(rows, arm, clock="event"):
    # Equal case weights, paired against the automatic backend.
    return math.exp(mean(math.log(center(r, arm, clock) / center(r, "A", clock)) for r in rows))


def tune(rows, tiles):
    if not rows or any(r["split"] != "dev" or r["t"] != 8 for r in rows):
        raise ValueError("Tuning is restricted to development T8")
    configs, scores = {}, {}
    for arm in "BCDE":
        scores[arm] = [{c: score(rows, f"{arm}{i}", c) for c in CLOCKS} for i in range(len(tiles))]
        best = min(range(len(tiles)), key=lambda i: scores[arm][i]["event"])
        configs[arm] = tiles[best]
    return dict(configs=configs, grid=tiles, shipped=tiles[0], relative_time=scores)


def freeze(tuning, rows):
    if any(r["split"] != "dev" for r in rows):
        raise ValueError("No confirmation inputs during selection")
    t8 = [r for r in rows if r["t"] == 8]
    scores = {a: {c: score(t8, a, c) for c in CLOCKS} for a in "ABCDE"}

    def simplest(arms):
        best = min(scores[a]["event"] for a in arms)
        return next(a for a in arms if scores[a]["event"] <= 1.01 * best)

    candidate = simplest("CDE")
    control = simplest("CD")
    eligibility = {a: [8] for a in "BCDE"}
    for t in (4, 5, 6, 7):
        subset = [r for r in rows if r["t"] == t]
        for a in "CDE":
            if subset and supports(a, t) and all(score(subset, a, c) < 1 for c in CLOCKS):
                eligibility[a].append(t)
    return dict(
        **tuning,
        candidate=candidate,
        control=control,
        tile=tuning["configs"][candidate],
        eligible_by_arm=eligibility,
        eligible_sizes=eligibility[candidate],
        selection_relative_time=scores,
        selection_rule=(
            "Fastest grouped T8 event time relative to A, prefer C then D then E within 1%. "
            "T8 always evaluated. Add T4–7 only when supported and faster than automatic "
            "in both development clocks."
        ),
    )


def collapsed(rows):
    """Equal case means within each group; only whole groups are trials."""
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    arms = list(rows[0]["checks"])
    result = {}
    for clock in CLOCKS:
        lat = {
            a: [mean(center(r, a, clock) for r in group) for _, group in sorted(by_group.items())]
            for a in arms
        }
        pairs = {}
        for ref in arms:
            for arm in arms:
                if ref == arm:
                    continue
                ratios = [x / y for x, y in zip(lat[ref], lat[arm], strict=True)]
                delta = [x - y for x, y in zip(lat[ref], lat[arm], strict=True)]
                pairs[f"{ref}/{arm}"] = dict(
                    group_speedup=ratios,
                    median_speedup=median(ratios),
                    min_speedup=min(ratios),
                    max_speedup=max(ratios),
                    group_saved_us=delta,
                    worst_saved_us=min(delta),
                    wins=sum(d > 0 for d in delta),
                )
        result[clock] = dict(group_latency_us=lat, comparisons=pairs)
    result["groups"] = sorted(by_group)
    result["all_groups_both_clocks_1_05"] = [
        pair
        for pair in result["event"]["comparisons"]
        if all(result[c]["comparisons"][pair]["min_speedup"] >= 1.05 for c in CLOCKS)
    ]
    return result
