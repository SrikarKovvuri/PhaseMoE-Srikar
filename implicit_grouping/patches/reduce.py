"""Report the applied equality guard under each automatic control's own tile."""

import argparse
from pathlib import Path
from statistics import mean, median

from implicit_grouping.benchmarks.reduce import ROOT, load, split, write


def groups(root):
    rows = load(root / "boundary/raw/boundary.json.gz")
    real = {
        r["inputs"][0]
        for r in load(root / "raw/real.json.gz")
        if r["kind"].startswith(("templated", "varied"))
    }
    assert len(rows) == 150 and len(real) == 60
    for r in rows:
        assert len(r["timing"]["orders"]) == 50
        is_real = r["kind"].startswith(("templated", "varied"))
        if is_real:
            real.remove(r["inputs"][0])
        else:
            assert 401 <= r["group"] <= 405
        assert all(c["passed"] for checks in r["checks"].values() for c in checks)
        for clock in ("event", "wall"):
            samples = {k.split("/")[0]: v[clock] for k, v in r["timing"]["samples_us"].items()}
            labels = [k[2:] for k in samples if k.startswith("A_")]
            best = min(labels, key=lambda k: median(samples["A_" + k]))
            for policy in [*labels, "best_native"]:
                label = best if policy == "best_native" else policy
                a, b = "A_" + label, "boundary_" + label
                assert r["specs"][a][1] == r["specs"][b][1]
                x, y = samples[a], samples[b]
                yield dict(
                    workload="OLMoE" if is_real else f"synthetic_{r['experts']}",
                    family=r["kind"],
                    layer=r["layer"],
                    group=r["group"],
                    duplicates=r["occupancy"][0]["duplicates"],
                    clock=clock,
                    policy=policy,
                    tile=label,
                    upstream=median(x),
                    patched=median(y),
                    paired_ratio=median(i / j for i, j in zip(x, y, strict=True)),
                )
    assert not real


def summary(cases):
    for key, rows in split(cases, ["workload", "clock", "policy"]):
        for subset, part in (
            ("all", rows),
            ("disjoint", [r for r in rows if not r["duplicates"]]),
            ("shared", [r for r in rows if r["duplicates"]]),
        ):
            if part:
                x, y = [mean(r[arm] for r in part) for arm in ("upstream", "patched")]
                yield dict(
                    **key,
                    subset=subset,
                    n=len(part),
                    upstream=x,
                    patched=y,
                    saved=x - y,
                    speedup=x / y,
                    regressions=sum(r["paired_ratio"] < 1 for r in part),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    path = parser.parse_args().root
    cases = list(groups(path))
    write(path / "boundary/pairs.csv", cases)
    write(path / "boundary/mix.csv", list(summary(cases)))
