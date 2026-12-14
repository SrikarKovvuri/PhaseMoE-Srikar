"""Check T8 graph rankings with no CUDA events in the timing loop."""

import argparse
import gzip
import hashlib
import json
import math
import random
import time
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from .audit import clocks, verify
from .reduce import ROOT, load, split, write


def paired(jobs, seed, rounds, *, eager):
    import torch

    assert not eager
    rng = random.Random(seed)
    stream = torch.cuda.current_stream()
    samples = {name + "/graph": {"single": [], "triple": []} for name in jobs}
    order = [(name, mode) for name in jobs for mode in ("single", "triple")]
    for job in jobs.values():
        for _ in range(3):
            job.graph.replay()
    stream.synchronize()
    orders, starts = [], []
    for _ in range(rounds):
        starts.append(time.time())
        rng.shuffle(order)
        orders.append(order.copy())
        for name, mode in order:
            replay = jobs[name].graph.replay
            count = 1 if mode == "single" else 3
            start = time.perf_counter_ns()
            for _ in range(count):
                replay()
            stream.synchronize()
            us = (time.perf_counter_ns() - start) / (1000 * count)
            samples[name + "/graph"][mode].append(us)
    return dict(
        orders=orders, samples_us=samples, round_start_epoch_s=starts, finish_epoch_s=time.time()
    )


def acquire(root, path):
    from importlib.metadata import version

    import torch

    from router_generated_schedule.measure import runfile
    from vllm_main_integration.environment.verify import VERSION

    from . import checks
    from .arms import synthetic_model
    from .run import generated, realizer

    assert version("vllm") == VERSION
    path.parent.mkdir(exist_ok=True)
    with torch.inference_mode(), runfile(path, "T8 host clock without events") as data:
        model = synthetic_model(256)
        basis = realizer(model.weights[2])
        data.update(factory=model.describe(), vllm=VERSION)
        with model.context(8), patch.object(checks, "paired", paired):
            for i, original in enumerate(load(root / "raw/confirm_e256.json.gz")):
                kind, g = original["kind"], original["group"]
                states, ids = generated(256, 8, kind, g, basis)
                names = ("shipped", "tuned_A", "tuned_grouped", "tuned_builder", "tuned_owner")
                specs = {k: original["specs"][k] for k in names}
                row = checks.measure(model, states, specs, 19870 + i, 50, ids)
                row.update(kind=kind, group=g, layer=0, seed=19870 + i)
                verify(row, "confirm")
                data["rows"].append(row)
                print(kind, g, flush=True)


def summarize(root, path):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    assert data["status"] == "complete" and len(data["rows"]) == 30
    rows = data["rows"]
    cases = []
    for old, row in zip(load(root / "raw/confirm_e256.json.gz"), rows, strict=True):
        for key in ("ids", "inputs", "probs", "kind", "group"):
            assert row[key] == old[key]
        assert verify(row, "confirm") == 10
        t = row["timing"]
        jobs = list(row["specs"])
        assert all(row["specs"][j] == old["specs"][j] for j in jobs)
        expected = sorted([j, m] for j in jobs for m in ("single", "triple"))
        assert len(t["orders"]) == 50 and all(sorted(order) == expected for order in t["orders"])
        for mode in ("single", "triple"):
            samples = {j: t["samples_us"][j + "/graph"][mode] for j in jobs}
            assert all(
                len(s) == 50 and all(math.isfinite(x) and x > 0 for x in s)
                for s in samples.values()
            )
            us = {j: median(s) for j, s in samples.items()}
            cases.append(
                dict(
                    mode=mode,
                    family=row["kind"],
                    group=row["group"],
                    best_native=min(us["shipped"], us["tuned_A"]),
                    **us,
                )
            )
    write(path.parent / "cases.csv", cases)
    mix = []
    for key, subset in split(cases, ["mode"]):
        for label, part in [
            ("all", subset),
            *[(k["family"], v) for k, v in split(subset, ["family"])],
        ]:
            fields = (
                "best_native",
                "shipped",
                "tuned_A",
                "tuned_grouped",
                "tuned_builder",
                "tuned_owner",
            )
            us = {k: mean(r[k] for r in part) for k in fields}
            mix.append(dict(**key, family=label, **us, ratio=us["best_native"] / us["tuned_owner"]))
    write(path.parent / "mix.csv", mix)
    write(
        path.parent / "clocks.csv",
        [
            dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                **clocks(path.with_suffix(".telemetry.csv"), rows),
            )
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--acquire", action="store_true")
    args = p.parse_args()
    archive = args.root / "wall_only" / "t8.json.gz"
    if args.acquire:
        acquire(args.root, archive)
    summarize(args.root, archive)
