"""Deterministic, text-free deployment and request plans for Qwen3.5."""

import random
from statistics import mean

from cross_hardware_validation.benchmarks.serving.common import digest, read, write

from ...workloads.prepare import manifest

CONCURRENCY = (1, 2, 4, 6, 8, 16)
TRAFFIC = ("decode", "prefill", "mixed", "staggered")


def plans(data, stage):
    """One workload per recorded cell. Rotate complete held-out T8 groups."""
    trials = {}
    for rep in range(1 if stage == "screen" else 5):
        screen = stage == "screen"
        bank = data["dev" if screen else "heldout" if stage == "confirm" else "unseen"]
        if not screen:
            cut = 8 * (rep % (len(bank) // 8))
            bank = bank[cut:] + bank[:cut]
        cells = {}
        for c in CONCURRENCY if screen else (4, 6, 8):
            for family in TRAFFIC if screen else ("decode",):
                n = min(16, 2 * c) if screen else (32 if c == 8 else c * 2)
                rows, offset = [], 0
                for i, r in enumerate(bank[:n]):
                    length = 48 if screen else (128 if c == 8 else 64)
                    if family == "prefill":
                        r, length = data["prefill"][i], 8
                    elif family == "mixed":
                        if i % 4 == 0:
                            r = data["prefill"][i // 4]
                        length = (8, 56, 24, 40)[i % 4]
                    elif family == "staggered":
                        if i:
                            offset += (0.033, 0.069, 0.021, 0.098)[i % 4]
                        length = (44, 16, 32, 56)[i % 4]
                    rows.append(
                        dict(
                            id=r["id"],
                            token_hash=r["token_hash"],
                            input=r["n"],
                            n=length,
                            at=round(offset, 4),
                        )
                    )
                cells[f"{family}_c{c}"] = dict(
                    concurrency=c, repetition=rep, family=family, requests=rows
                )
        order = list(cells)
        random.Random(800 + rep).shuffle(order)
        trials[str(rep)] = {key: cells[key] for key in order}
    return trials


def deployments(stage, arms):
    """Two reversed confirmation blocks, reusing the adjacent central engine."""
    if stage == "screen":
        return [dict(arm=a, variant=a, reps=[0]) for a in arms] + [
            dict(arm="A", variant="noise", reps=[0])
        ]
    if stage in ("replicate", "recheck"):
        # The independent allocation is a separate deployment-order sensitivity
        # check. Five paired request orders share one warm deployment per arm.
        return [dict(arm=a, variant=a, reps=list(range(5))) for a in arms]
    jobs = []
    for order, reps in [(arms, [0, 1]), (list(reversed(arms)), [2, 3, 4])]:
        for a in order:
            if jobs and jobs[-1]["arm"] == a:
                jobs[-1]["reps"].extend(reps)
            else:
                jobs.append(dict(arm=a, variant=a, reps=reps.copy()))
    return jobs


def freeze(folder, stage, data, args, selection, arms):
    settings = dict(
        capacity=args.capacity,
        length=args.length,
        memory=args.memory,
        batch_tokens=args.batch_tokens,
        capture_sizes=args.capture_sizes,
    )
    record = dict(
        stage=stage,
        settings=settings,
        selection=selection,
        workloads=digest(manifest(data)),
        trials=plans(data, stage),
        arms=arms,
        deployments=deployments(stage, arms),
    )
    path = folder / "manifest.json"
    if stage != "screen":
        prev = read(folder.parent / "screen" / "manifest.json")
        if any(prev[k] != record[k] for k in ("settings", "workloads", "selection")):
            raise ValueError("Confirmation settings must match screen")
    if stage == "recheck":
        original = read(folder.parent / "replicate" / "manifest.json")
        if original["trials"] != record["trials"] or set(original["arms"]) != set(arms):
            raise ValueError("Recheck must reuse the original unseen requests and variants")
    if path.exists() and read(path) != record:
        # Allow a memory-related startup recovery only before collecting any
        # measurements. Preserve the original failed startup manifest.
        if any((folder / "gates").glob("*")) or any((folder / "raw").glob("*")):
            raise ValueError("Resumption would change the frozen study")
        old = read(path)
        write(folder / "preflight" / (digest(old) + ".json"), old)
    write(path, record)
    return record


def rank_screen(folder):
    """Score the predeclared development endpoint. Prefer simple paths within 0.5%."""
    m = read(folder / "manifest.json")
    summary = {}
    exact = {}
    for arm in [*m["arms"], "noise"]:
        path = folder / "gates" / f"{arm}.json"
        if not path.exists():
            continue
        gate = read(path)
        if not gate.get("admitted"):
            continue
        rows = []
        for name in ("decode_c4", "decode_c6", "decode_c8"):
            file = folder / "raw" / f"{arm}_{name}_0.json.gz"
            if not file.exists():
                break
            r = read(file)
            if r["request_digest"] != digest(m["trials"]["0"][name]):
                raise ValueError("Mismatched development inputs")
            if r["metrics"]["failures"]:
                break
            rows.append(r["metrics"])
        if len(rows) == 3:
            summary[arm] = rows
            exact[arm] = gate["auto_exact"]
    scores = {}
    if "A" not in summary:
        raise ValueError("Missing complete stock development screen")
    for arm, rows in summary.items():
        scores[arm] = mean(
            (row["tok_s"] / base["tok_s"] + base["itl_p50_ms"] / row["itl_p50_ms"]) / 2
            for row, base in zip(rows, summary["A"], strict=True)
        )
    eligible = [a for a in "CDE" if a in scores]
    if any(exact[a] for a in eligible):
        eligible = [a for a in eligible if exact[a]]
    primary = secondary = None
    if eligible:
        best = max(scores[a] for a in eligible)
        primary = next(a for a in eligible if scores[a] >= 0.995 * best)
        other = [a for a in eligible if a != primary]
        if other:
            secondary = "E" if "E" in other else max(other, key=scores.get)
    return dict(
        primary=primary,
        secondary=secondary,
        development_scores=scores,
        evidence=digest(m),
        stock_noise=scores.get("noise"),
        exact=exact,
    )
