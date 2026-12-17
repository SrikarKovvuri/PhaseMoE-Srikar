"""Compare independent crossover reduction to archived pairwise estimates."""

import argparse
import csv
import math
from pathlib import Path


def read(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def verify(actual, target):
    if not math.isclose(float(actual), float(target), abs_tol=1e-8):
        raise ValueError((actual, target))


def main(repo, out):
    pairs = read(out / "pairwise.csv")
    rows = read(out / "crossover.csv")
    count = 0
    names = dict(A="auto", B="direct", C="grouped", D="builder", E="implicit", N="shipped")
    q = repo / "qwen35_validation/results/comparison"
    for r in read(q / "paired.csv"):
        if r["split"] not in ("heldout", "unseen"):
            continue
        geom = "matched" if r["arm"].endswith("m") else "selected"
        a, b = names[r["baseline"][0]], names[r["arm"][0]]
        (got,) = [
            p
            for p in pairs
            if p["route"] == "all"
            and p["cohort"] == r["split"]
            and p["geometry"] == geom
            and (p["reference"], p["candidate"]) == (a, b)
        ]
        for old, new in (
            ("ratio", "ratio"),
            ("mean_saved_us", "saved_us"),
            ("min_group", "min"),
            ("max_group", "max"),
        ):
            verify(got[r["clock"] + "_" + new], r[old])
        count += 1
    print(count, "Qwen paired records reproduce")
    count = 0
    for key, fname in [("step1", "scaling"), ("step64", "late_scaling")]:
        for r in read(q / (fname + ".csv")):
            for got in (
                v
                for v in rows
                if v["scope"] == "scaling" and v["route"] == key and v["t"] == r["t"]
            ):
                for old, new in names.items():
                    if got["geometry"] == "matched" and old not in ("A", "N"):
                        old += "m"
                    for clock in ("event", "wall"):
                        x = got[clock + "_" + new + "_us"]
                        if x:
                            verify(x, r[old + "_" + clock])
                            count += 1
    print(count, "Qwen grid values reproduce, including shared controls")
    count = 0
    names = {"auto": "auto", "A": "direct", "Bm": "grouped", "Cm": "builder", "Dm": "implicit"}
    for gpu in ("l40s", "h100"):
        root = repo / "cross_hardware_validation/results" / gpu
        for r in read(root / "replicate/matched.csv"):
            if r["arm"] not in names:
                continue
            ref, cand = names[r["baseline"]], names[r["arm"]]
            eligible = [
                p
                for p in pairs
                if p["cohort"] == "replicate"
                and p["gpu"] == gpu.upper()
                and p["geometry"] == "matched"
                and p["route"] == r["family"]
                and {p["reference"], p["candidate"]} == {ref, cand}
            ]
            (got,) = eligible
            ratio = float(got[r["clock"] + "_ratio"])
            delta = float(got[r["clock"] + "_saved_us"])
            if got["reference"] != ref:
                ratio, delta = 1 / ratio, -delta
            else:
                verify(got["pass105_both"], r["groups_passing_both"])
            verify(ratio, r["ratio"])
            verify(delta, r["saved_us"])
            count += 1
    print(count, "Phase 2 paired replicate records reproduce")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    main(args.repo, args.out)
