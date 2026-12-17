"""Offline reanalysis of the two historical PhaseMoE GPU studies. Python 3.10+.

Run: python crossover.py --repo PATH_TO_PHASEMOE --out RESULTS_FOLDER
Independent of torch/CUDA. Does not execute or import code from the input tree.
"""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

CLOCKS = ("event", "wall")
MAIN = (0, 9, 19, 29, 39)
STEPS = (1, 16, 64, 128)
GRID = (1, 2, 3, 4, 6, 7, 8, 9, 12, 16, 32, 64)
TRITON = ("direct", "grouped", "builder", "implicit")
METHODS = ("auto", "shipped", *TRITON, "stock_tuned")
Q_MAP = dict(auto="A", shipped="N", direct="B", grouped="C", builder="D", implicit="E")


def read(p):
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf8") as f:
        return json.load(f)


def write(p, records):
    with p.open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)


def verify(condition, details):
    if not condition:
        raise ValueError(details)


def routes(ids, t, experts):
    verify(len(ids) == t, "token count")
    for row in ids:
        verify(len(row) == len(set(row)) == 8 and min(row) >= 0 and max(row) < experts, "route")
    return len({i for row in ids for i in row})


def measure(r, rounds):
    timing = r["timing"]
    samples = timing["samples_us"]
    verify(set(samples) == {k + "/graph" for k in r["checks"]}, "arm set")
    verify(len(timing["orders"]) == rounds, "round count")
    verify(all(sorted(order) == sorted(samples) for order in timing["orders"]), "incomplete round")
    r["values"] = {}
    for arm, data in samples.items():
        vals = {}
        for clock in CLOCKS:
            batch = data[clock]
            verify(
                len(batch) == rounds and all(math.isfinite(v) and v > 0 for v in batch), "sample"
            )
            vals[clock] = median(batch)
        r["values"][arm.split("/")[0]] = vals
    r["rounds"] = rounds


def check_q(r):
    verify(r["passed"] and r["rounds"] >= 30, "Qwen failed case")
    for test in r["checks"].values():
        verify(test["passed"], "numerical gate")
        for x in [test, test.get("capture", test)]:
            verify(x["ordered_ids_exact"] and x["probabilities_close"], "routing gate")
    active = routes(r["ids"], r["t"], 256)
    verify(active == r["active"], "active experts")
    r["reuse"] = 1 - active / (8 * r["t"])
    verify(math.isclose(r["reuse"], r["overlap"]), "reuse")
    measure(r, r["rounds"])


def tile(cfg):
    if not cfg:
        return ""
    return "/".join(
        str(cfg[k])
        for k in (
            "BLOCK_SIZE_M",
            "BLOCK_SIZE_N",
            "BLOCK_SIZE_K",
            "GROUP_SIZE_M",
            "num_warps",
            "num_stages",
        )
    )


class Study:
    def __init__(self):
        self.map, self.pairs, self.tiles = [], [], []

    def add(
        self,
        cases,
        *,
        study,
        gpu,
        cohort,
        scope,
        route,
        mode,
        t,
        experts,
        width,
        stock_path,
        keys,
        buckets,
        comment="",
    ):
        groups = defaultdict(list)
        for r, g in zip(cases, buckets, strict=True):
            groups[g].append(r)
        sizes = {len(v) for v in groups.values()}
        verify(len(sizes) == 1, "unbalanced groups")
        verify(len({r["rounds"] for r in cases}) == 1, "rounds")
        fields = dict(
            study=study,
            gpu=gpu,
            cohort=cohort,
            scope=scope,
            route=route,
            geometry=mode,
            t=t,
            experts=experts,
            topk=8,
            hidden=2048,
            width=width,
            stock_path=stock_path,
            cases=len(cases),
            groups=len(groups),
            rounds_per_case=cases[0]["rounds"],
            reuse=mean(r["reuse"] for r in cases),
            caveat=comment,
        )
        config = {}
        for method, name in keys.items():

            def spec(r):
                if "dispatch" in r:
                    return r["dispatch"][name]["tile"]
                return r["path"]["config"] if name == "shipped" else r["specs"][name][1]

            tiles = {tile(spec(r)) for r in cases}
            verify(len(tiles) == 1, ("tiles", fields, name, tiles))
            config[method] = tiles.pop()
        if mode in ("matched", "fixed"):
            verify(
                len({v for k, v in config.items() if k in TRITON}) == 1,
                ("geometry", fields, config),
            )
        self.tiles.append({**fields, **{k: config.get(k, "") for k in METHODS}})
        data = {}
        for clock in CLOCKS:
            data[clock] = {
                m: [mean(r["values"][key][clock] for r in group) for group in groups.values()]
                for m, key in keys.items()
            }
        experiment = {}
        for clock, grid in data.items():
            lat = {k: mean(v) for k, v in grid.items()}
            picks = sorted((k for k in TRITON if k in lat), key=lat.get)
            top, runner = picks[:2]
            all_best, all_runner = sorted(lat, key=lat.get)[:2]
            prefix = clock + "_"
            experiment[prefix + "best_all"] = all_best
            experiment[prefix + "runner_all"] = all_runner
            experiment[prefix + "margin_all_us"] = lat[all_runner] - lat[all_best]
            experiment[prefix + "runner_over_best_all"] = lat[all_runner] / lat[all_best]
            experiment[prefix + "group_wins_all"] = sum(
                all(grid[all_best][g] < grid[j][g] for j in grid if j != all_best)
                for g in range(len(groups))
            )
            # Repeated copies of the native route share a tile, but use different captured graphs.
            experiment[prefix + "same_path_spread"] = ""
            if study == "qwen35" and scope != "supplied":
                copies = ["N", "Bm" if stock_path == "direct" else "Cm"]
                if t not in (2, 4, 8):
                    copies.append("E")
                if t > 8:
                    copies.append("D")
                for r in cases:
                    verify(
                        all(
                            r["dispatch"][arm]["path"] == stock_path
                            and r["dispatch"][arm]["tile"] == r["dispatch"]["N"]["tile"]
                            for arm in copies
                        ),
                        "native control tile mismatch",
                    )
                means = [mean(r["values"][arm][clock] for r in cases) for arm in copies]
                experiment[prefix + "same_path_spread"] = max(means) / min(means) - 1
            experiment[prefix + "best_strategy"] = top
            experiment[prefix + "runner"] = runner
            experiment[prefix + "margin_us"] = lat[runner] - lat[top]
            experiment[prefix + "runner_over_best"] = lat[runner] / lat[top]
            experiment[prefix + "group_wins"] = sum(
                all(grid[top][g] < grid[j][g] for j in picks if j != top)
                for g in range(len(groups))
            )
            experiment.update({prefix + k + "_us": lat.get(k, "") for k in METHODS})
        self.map.append({**fields, **experiment})
        for a, b in combinations([m for m in METHODS if m in keys], 2):
            pair = dict(**fields, reference=a, candidate=b)
            ratios = []
            for clock, values in data.items():
                x, y = values[a], values[b]
                by_group = [u / v for u, v in zip(x, y, strict=True)]
                ratios.append(by_group)
                pair[clock + "_ratio"] = mean(x) / mean(y)
                pair[clock + "_saved_us"] = mean(x) - mean(y)
                pair[clock + "_min"] = min(by_group)
                pair[clock + "_max"] = max(by_group)
                pair[clock + "_group_ratios"] = " ".join(f"{v:.7f}" for v in by_group)
            paired = list(zip(*ratios, strict=True))
            self.pairs.append(
                dict(
                    **pair,
                    wins_both=sum(min(z) > 1 for z in paired),
                    pass105_both=sum(min(z) >= 1.05 for z in paired),
                )
            )


def qwen(study, root):
    def add(cases, cohort, scope, route, t, buckets, comment=""):
        fixed = scope == "supplied"
        candidates = Q_MAP.copy()
        if fixed:
            candidates.pop("shipped")
        elif t > 8:
            candidates.pop("builder")
        if t not in (2, 4, 8):
            candidates.pop("implicit")
        for r in cases:
            verify(r["t"] == t and r["routed_only"] == fixed, "scope")
            verify(r["dispatch"]["A"]["backend"] == "FlashInfer CuTeDSL", "backend")
            if not fixed:
                verify(r["dispatch"]["N"]["path"] == ("direct" if t <= 8 else "grouped"), "native")
            for method, name in Q_MAP.items():
                if method in TRITON:
                    verify(r["dispatch"][name]["active"] == (method in candidates), "eligibility")
        modes = ("matched", "selected")
        if fixed:
            modes = ("selected",) if route.startswith("partition") else ("fixed",)
        for mode in modes:
            keys = {
                k: (v + "m" if mode == "matched" and k in TRITON else v)
                for k, v in candidates.items()
            }
            for name in keys.values():
                if name not in ("A", "N"):
                    verify(all(r["dispatch"][name]["active"] for r in cases), "fallback")
            study.add(
                cases,
                study="qwen35",
                gpu="H100",
                cohort=cohort,
                scope=scope,
                route=route,
                mode=mode,
                t=t,
                experts=256,
                width=cases[0]["width"],
                keys=keys,
                buckets=buckets,
                stock_path="" if fixed else ("direct" if t <= 8 else "grouped"),
                comment=comment,
            )

    verify(
        read(root / "heldout/system.json")["uuid"]
        != read(root / "unseen/system.json")["uuid"]
        == read(root / "controls/device.json")["uuid"],
        "Qwen GPU allocations",
    )
    grid = defaultdict(list)
    for cohort, n in (("heldout", 5), ("unseen", 4)):
        seq = []
        for file in sorted((root / cohort / "natural").glob("*.json.gz")):
            r = read(file)
            if r["layer"] not in MAIN:
                continue
            check_q(r)
            verify(len(set(r["source"])) == 8, "distinct requests")
            verify(
                all("capture" in c and c["shared_exact"] for c in r["checks"].values()), "capture"
            )
            seq.append(r)
            if cohort == "heldout" and r["layer"] in (0, 19, 39) and r["step"] == 1:
                grid[1, 8].append(r)
        verify(
            sorted((r["group"], r["step"], r["layer"]) for r in seq)
            == sorted((g, s, l) for g in range(n) for s in STEPS for l in MAIN),
            "natural matrix",
        )
        for step in (None, *STEPS):
            cases = [r for r in seq if step is None or r["step"] == step]
            add(
                cases,
                cohort,
                "natural",
                "all" if step is None else f"step{step}",
                8,
                [r["group"] for r in cases],
            )
    for file in sorted((root / "heldout/scaling").glob("*.json.gz")):
        r = read(file)
        check_q(r)
        grid[1, r["t"]].append(r)
    controls = defaultdict(list)
    for file in sorted((root / "controls").glob("*.json.gz")):
        if file.name.startswith("failed"):
            continue
        for r in read(file):
            check_q(r)
            if file.name.startswith("late_"):
                grid[64, r["t"]].append(r)
            else:
                controls[r["family"], r["route"], r["width"]].append(r)
    verify(set(grid) == {(s, t) for s in (1, 64) for t in GRID}, "Qwen scaling grid")
    for (step, t), cases in sorted(grid.items()):
        verify(
            sorted((r["group"], r["layer"]) for r in cases)
            == sorted((g, l) for g in range(5 if t <= 9 else 1) for l in (0, 19, 39)),
            "grid coverage",
        )
        verify(all(r["step"] == step for r in cases), "step")
        note = "T64 mixes positions" if t == 64 else ("single source batch" if t > 9 else "")
        if t == 9:
            note = "wraparound requests"
        if t == 1 and step == 64:
            note = "same-path discrepancy, exclude"
        add(
            cases,
            "heldout_gpu1" if step == 1 else "heldout_gpu2",
            "scaling",
            f"step{step}",
            t,
            [r["group"] for r in cases],
            note,
        )
    for g in range(5):
        cases = [
            r
            for (family, _, _), rr in controls.items()
            if family != "partition"
            for r in rr
            if r["group"] == g
        ]
        verify(
            len(cases) == 4
            and len({(r["x_sha256"], r["weights_sha256"]) for r in cases}) == 1
            and len({r["ids_sha256"] for r in cases if r["route"] == "uniform"}) == 1,
            "width controls",
        )
    verify(len(controls) == 9, "control matrix")
    for (family, route, width), cases in sorted(controls.items()):
        if family == "partition":
            verify(len(cases) == 100, "partition count")
            buckets = [(r["layer"], r["step"]) for r in cases]
            note = "reused requests, layer-position means"
        else:
            verify(len(cases) == 5, "control count")
            buckets = [r["group"] for r in cases]
            note = "synthetic weights" if family == "width" else "trained weights"
        add(cases, "heldout_gpu2", "supplied", family + "_" + route, 8, buckets, note)


def phase2(study, root):
    for gpu in ("h100", "l40s"):
        original = set()
        for cohort in ("kernel", "replicate"):
            base = root / gpu / cohort
            matrix = defaultdict(list)
            for file in sorted((base / "raw").glob("*.json.gz")):
                if not file.name.startswith(("e", "real_t", "overlap")):
                    continue
                for r in read(file):
                    verify(
                        all(
                            len(ch) == 2 and all(v["passed"] for v in ch)
                            for ch in r["checks"].values()
                        ),
                        "Phase 2 correctness",
                    )
                    verify(r["controlled"] == (gpu == "h100"), "Phase 2 backend")
                    if cohort == "kernel":
                        original.add(r["inputs"][0])
                    else:
                        verify(r["inputs"][0] not in original, "repeat leakage")
                    t, e = r["tokens"], r["experts"]
                    active = routes(r["ids"][0], t, e)
                    verify(active == r["occupancy"][0]["active"], "Phase 2 occupancy")
                    r["reuse"] = 1 - active / (8 * t)
                    measure(r, 25 if cohort == "kernel" and r["split"] == "synthetic" else 50)
                    matrix[r["split"], r["family"], t, e].append(r)
            verify(
                sum(map(len, matrix.values())) == (217 if cohort == "kernel" else 40),
                "Phase 2 matrix",
            )
            for (split, route, t, e), cases in sorted(matrix.items()):
                stock = cases[0]["path"]["path"]
                verify(all(r["path"]["path"] == stock for r in cases), "dispatch")
                cases.sort(key=lambda r: r["group"])
                if split == "real":
                    buckets = [r["group"] for r in cases]
                    note = "group IDs pooled across cohorts and layers"
                elif cohort == "replicate" and route == "uniform":
                    buckets = [i // 5 for i in range(25)]
                    note = "five consecutive blocks of five new seeds"
                else:
                    buckets = [r["group"] for r in cases]
                    note = "one seed per group"
                for mode in ("matched", "selected"):
                    suffix = "m" if mode == "matched" else ""
                    keys = {
                        "shipped": "shipped",
                        "grouped": "B" + suffix,
                        "builder": "C" + suffix,
                        "implicit": "D" + suffix,
                        "direct" if stock == "direct" else "stock_tuned": "A",
                    }
                    if gpu == "h100":
                        keys["auto"] = "auto"
                    for r in cases:
                        for key in set(keys.values()) - {"auto"}:
                            verify(
                                not r["launch_from_dispatch"][key]["fallback"],
                                "Phase 2 eligibility",
                            )
                    study.add(
                        cases,
                        study="phase2",
                        gpu=gpu.upper(),
                        cohort=cohort,
                        scope=split,
                        route=route,
                        mode=mode,
                        t=t,
                        experts=e,
                        width=1024,
                        stock_path=stock,
                        keys=keys,
                        buckets=buckets,
                        comment=note,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    study = Study()
    qwen(study, args.repo / "qwen35_validation/results/block")
    phase2(study, args.repo / "cross_hardware_validation/results")
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in (("crossover", study.map), ("pairwise", study.pairs), ("tiles", study.tiles)):
        write(args.out / (name + ".csv"), data)
        print(name, len(data))


if __name__ == "__main__":
    main()
