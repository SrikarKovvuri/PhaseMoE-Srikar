"""Summarize measured T2 overlap by request group; retain separate decode-step censuses."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median


def write(path, rows):
    with path.open("w", newline="") as f:
        cols = list(dict.fromkeys(c for row in rows for c in row))
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def analyze(files, out):
    out.mkdir(parents=True, exist_ok=True)
    measured, census = [], []
    for path in files:
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        assert d["status"] == "complete"
        for r in d.get("route_census", []):
            if r["live_t"] == 2:
                census.append(
                    dict(
                        archive=path.name,
                        layer=r["layer"],
                        group=r["group"],
                        generated_step=r["step"],
                        shared=r["occupancy"]["pair_overlap"][0],
                        active=r["occupancy"]["active"],
                    )
                )
        for r in d["rows"]:
            if r["live_t"] != 2:
                continue
            one = dict(
                archive=path.name,
                workload=r["kind"],
                layer=r["layer"],
                group=r["group"],
                step=r["step"],
                shared=r["occupancy"]["pair_overlap"][0],
                active=r["occupancy"]["active"],
            )
            s = r["timing"]["samples_us"]
            for control, target in (
                ("A", "E"),
                ("E", "B"),
                ("A", "B"),
                ("C_parallel", "D_parallel"),
                ("policy_group", "policy"),
                ("A", "policy"),
            ):
                if target + "/graph" not in s or control + "/graph" not in s:
                    continue
                for clock in ("event", "wall"):
                    a = s[control + "/graph"][clock]
                    b = s[target + "/graph"][clock]
                    one[f"{control}_over_{target}_{clock}"] = median(x / y for x, y in zip(a, b))
                    one[f"{control}_minus_{target}_{clock}_us"] = median(
                        x - y for x, y in zip(a, b)
                    )
            measured.append(one)
    write(out / "real_two_token_groups.csv", measured)
    write(out / "real_two_token_census.csv", census)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=root / "results/processed")
    a = p.parse_args()
    analyze(a.archives, a.out)
