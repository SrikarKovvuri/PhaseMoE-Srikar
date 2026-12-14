"""Development-only selection and archive format for the Phase 2A paired experiment."""

import gzip
import json
from statistics import mean, median

TAGS = dict(A="A", B="grouped", C="builder", D="owner", E="D_parallel")


def write(path, data):
    """Close and rename every unit of work. An interrupted write never becomes a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name("." + path.name + ".partial")
    packed = path.suffix == ".gz"
    with gzip.open(scratch, "wt", compresslevel=2) if packed else scratch.open("w") as f:
        json.dump(data, f, allow_nan=False, indent=None if packed else 2)
    scratch.replace(path)


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return json.load(f)


def valid(row, key):
    tests = row["checks"].get(key, [])
    return len(tests) == 2 and all(c["passed"] for c in tests)


def samples(row, name, clock="event"):
    return row["timing"]["samples_us"][name + "/graph"][clock]


def latency(row, name, clock="event"):
    return median(samples(row, name, clock))


def search_space(tiles, *, sm90=False):
    # The original catalog includes the device default, four portable geometries,
    # and now one higher-occupancy alternative with eight warps.
    base = tiles[0]
    extra = dict(
        base,
        BLOCK_SIZE_M=16,
        BLOCK_SIZE_N=128,
        BLOCK_SIZE_K=64,
        GROUP_SIZE_M=1,
        num_warps=8,
        num_stages=3,
    )
    catalog = list(tiles)
    proposals = [extra]
    if sm90:
        # Vary staging and warp count independently at the shipped tile.
        proposals.extend((dict(base, num_stages=3), dict(base, num_warps=8)))
    for item in proposals:
        if item not in catalog:
            catalog.append(item)
    return catalog


def jobs(tiles, tags):
    return {
        f"{key}_{i}": (TAGS[key], tile)
        for i, tile in enumerate(tiles)
        for key in tags
        if key != "D" or tile["BLOCK_SIZE_M"] in (16, 32)
    }


def choose(training, screen, tiles, choices):
    """Minimize mean development latency, keeping the zero-overlap case as a risk check."""
    rows = [r for r in training if r["family"] != "overlap_0"]
    if not rows or any(r["split"] != "tune" for r in training):
        raise ValueError("Use development data only")
    failed = [
        name
        for name in training[0]["specs"]
        if name != "auto" and any(not valid(r, name) for r in training)
    ]
    cost = {
        name: mean(latency(r, name) for r in rows)
        for name in training[0]["specs"]
        if name not in failed and name != "auto"
    }
    configs, winners = {}, {}
    for k in TAGS:
        eligible = [n for n in cost if n.startswith(k + "_")]
        if eligible and all(valid(r, k) for r in screen if k in r["specs"]):
            winners[k] = min(eligible, key=cost.get)
            configs[k] = training[0]["specs"][winners[k]][1]
    if "A" not in configs:
        raise ValueError("No numerically eligible Triton baseline")
    scores = {k: cost[v] for k, v in winners.items()}
    disjoint = [r for r in training if not r["occupancy"][0]["duplicates"]]
    risk = (
        {
            k: mean(latency(r, v) / latency(r, winners["A"]) for r in disjoint)
            for k, v in winners.items()
        }
        if disjoint
        else {}
    )
    order = sorted(
        (k for k in configs if k != "A"), key=lambda k: (risk.get(k, 1) > 1.05, scores[k])
    )
    # Within 0.5% of the fastest risk-compatible path, prefer the smallest intervention.
    if order:
        top = order[0]
        tied = [
            k
            for k in order
            if scores[k] <= 1.005 * scores[top]
            and (risk.get(k, 1) > 1.05) == (risk.get(top, 1) > 1.05)
        ]
        order = sorted(tied) + [k for k in order if k not in tied]
    winner = next((k for k in order if k in choices), None)
    return dict(
        stock=configs["A"],
        shipped=tiles[0],
        candidate=winner,
        tile=configs.get(winner),
        candidate_ranking=order,
        configs=configs,
        scores_us=scores,
        disjoint_ratio=risk,
        invalid=failed,
        selected=winners,
        catalog=tiles,
        cost_us=cost,
        supported=winner is not None,
    )


def frozen_specs(selection, matched=True):
    """Retain the same geometry even if a different tile won for a candidate."""
    base = selection["stock"]
    result = {"shipped": ("A", None)}
    for arm, cfg in selection["configs"].items():
        result[arm] = TAGS[arm], cfg
        if matched and arm != "A" and (arm != "D" or base["BLOCK_SIZE_M"] in (16, 32)):
            result[arm + "m"] = TAGS[arm], base
    if matched and "E" in selection["configs"]:
        # Keep projection, selection and expert arithmetic fixed to isolate schedule fusion.
        result["separate"] = "C_parallel", base
    return result
