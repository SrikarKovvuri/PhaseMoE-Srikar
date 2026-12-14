"""Summarize graph trials. Retain per-group comparisons and wall as well as GPU times."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from retest_vllm.verify_archives import audit

ROOT = Path(__file__).resolve().parents[1] / "results"


def write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    if data["status"] != "complete":
        raise ValueError(path)
    audit(data)
    return data["rows"]


def compare(row, clock, static):
    samples = {
        k.split("/")[0]: v[clock]
        for k, v in row["timing"]["samples_us"].items()
        if all(c["passed"] for c in row["checks"][k.split("/")[0]])
    }

    def fastest(*keys):
        choices = [k for k in keys if k in samples]
        return min(choices, key=lambda k: median(samples[k])) if choices else None

    baseline = fastest("A", "shipped", "tuned_A", "prior_A")
    previous = fastest("prior_D_parallel", "tuned_D_parallel", "prior_builder", "tuned_builder")
    if not baseline:
        raise ValueError("No eligible upstream control")
    methods = {
        k: "tuned_" + k if "tuned_" + k in samples else k
        for k in ("direct", "grouped", "builder", "owner", "D_parallel")
    }
    policies = [methods[k] for k in ("direct", "grouped", "owner")]
    candidates = {
        "best_native": baseline,
        "best_previous": previous,
        "oracle": fastest(*policies),
        "static": methods.get(static, baseline),
    }
    candidates.update({name: name for name in samples})
    result = {k: samples[v] for k, v in candidates.items() if v in samples}
    row_stats = {}
    if methods["owner"] in samples:
        for name, control in result.items():
            # At shared geometry, isolate addressing from tile selection.
            fixed = name in ("A", "direct", "grouped", "builder", "D_parallel", "free", "owner")
            times = samples["owner" if fixed and "owner" in samples else methods["owner"]]
            row_stats[name + "_over_owner"] = median(a / b for a, b in zip(control, times))
            row_stats[name + "_minus_owner"] = median(a - b for a, b in zip(control, times))
    return dict(
        clock=clock,
        native_choice=baseline,
        previous_choice=previous,
        static_choice=candidates["static"],
        oracle_choice=candidates["oracle"],
        **{k: median(v) for k, v in result.items()},
        **row_stats,
    )


def group_rows(root, path):
    for row in load(path):
        e, t = row["experts"], row["tokens"]
        label = "real" if path.name.startswith(("real.", "router.", "matched.")) else f"e{e}_t{t}"
        freeze = root / f"frozen_{label}.json"
        static = json.loads(freeze.read_text())["static"] if "tuned_A" in row["specs"] else None
        if path.name.startswith("neighbors_"):
            static = "owner" if 4 * t * 8 <= e else "grouped"
        occ = row["occupancy"][0]
        key = dict(
            run=path.name.split(".")[0],
            experts=e,
            tokens=t,
            family=row["kind"],
            layer=row["layer"],
            group=row["group"],
            active=occ["active"],
            duplicates=occ["duplicates"],
            path=row["path"]["path"],
            rounds=len(row["timing"]["orders"]),
        )
        for clock in ("event", "wall"):
            yield dict(**key, **compare(row, clock, static))


def split(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    for key, cases in groups.items():
        yield dict(zip(fields, key)), cases


def summarize(rows):
    for key, cases in split(rows, ["run", "experts", "tokens", "family", "layer"]):
        by_group = defaultdict(list)
        for row in cases:
            by_group[row["group"]].append(row)
        passes = sum(
            len(pair) == 2
            and {r["clock"] for r in pair} == {"event", "wall"}
            and all(r.get("best_native_over_owner", 0) >= 1.05 for r in pair)
            for pair in by_group.values()
        )
        for clk, sub in split(cases, ["clock"]):
            out = dict(
                **key,
                **clk,
                groups=len(sub),
                path=sub[0]["path"],
                mean_active=mean(r["active"] for r in sub),
                both_passes=passes,
                confirmed=passes == len(sub) == len(by_group) == 5
                and all(r["rounds"] >= 50 and "tuned_owner" in r and "tuned_A" in r for r in sub),
            )
            for field in sub[0]:
                if field in ("group", "active", "duplicates") or field in out:
                    continue
                if isinstance(sub[0][field], (int, float)) and all(field in r for r in sub):
                    v = [r[field] for r in sub]
                    out[field] = median(v)
                    if field == "best_native_over_owner":
                        out.update(low=min(v), high=max(v))
            yield out


def fixed_mix(rows):
    # Equal weight per request group, layer and (for synthetic) route family.
    for row in rows:
        row["population"] = row["family"] if row["run"] in ("real", "router") else "all"
    for key, cases in split(rows, ["run", "experts", "tokens", "population", "clock"]):
        out = dict(
            **key,
            cases=len(cases),
            path=cases[0]["path"],
            avg_duplicates=mean(r["duplicates"] for r in cases),
        )
        for k in cases[0]:
            if k in ("group", "active", "duplicates", "layer", "rounds") or k in out:
                continue
            if k.endswith(("_over_owner", "_minus_owner")):
                continue
            if all(k in r and isinstance(r[k], (int, float)) for r in cases):
                out[k] = mean(r[k] for r in cases)
        for k in (
            "tuned_owner",
            "tuned_grouped",
            "tuned_builder",
            "tuned_D_parallel",
            "static",
            "oracle",
            "owner",
            "direct",
            "grouped",
            "free",
        ):
            if k in out:
                out["vs_" + k] = out["best_native"] / out[k]
                out["saved_" + k] = out["best_native"] - out[k]
        yield out


def process(root, names):
    rows = [r for name in names for r in group_rows(root, root / "raw" / (name + ".json.gz"))]
    write(root / "pairs.csv", rows)
    write(root / "families.csv", list(summarize(rows)))
    write(root / "mix.csv", list(fixed_mix(rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    process(args.root, args.names)
