"""Small CPU regressions for development selection and graph reductions."""

import csv

import pytest

from cross_hardware_validation.benchmarks.kernel.design import (
    choose,
    frozen_specs,
    jobs,
    write,
)
from cross_hardware_validation.benchmarks.kernel.reduce import reduce


def row(specs, us, split="tune", group=1):
    samples = {key + "/graph": dict(event=[v] * 50, wall=[v + 5] * 50) for key, v in us.items()}
    return dict(
        specs=specs,
        timing=dict(samples_us=samples, orders=[list(samples) for _ in range(50)]),
        checks={k: [{"passed": True}, {"passed": True}] for k in specs},
        occupancy=[dict(active=15, duplicates=1)],
        family="decode",
        phase="decode",
        split=split,
        group=group,
        layer=0,
        cohort="varied",
        experts=64,
        tokens=2,
        path=dict(path="direct"),
        controlled="auto" in specs,
    )


def test_exclude_risk_and_failed_routes_before_selection():
    tiles = [{"BLOCK_SIZE_M": 16}, {"BLOCK_SIZE_M": 32}]
    specs = jobs(tiles, "ABCDE")
    us = {name: 105 for name in specs}
    us.update(A_1=100, B_1=91, C_1=85, D_0=70, E_1=92)
    training = row(specs, us)
    training["checks"]["D_0"][1]["passed"] = False
    disjoint = row(specs, dict(us, C_1=118))
    disjoint["family"] = "overlap_0"
    disjoint["occupancy"][0]["duplicates"] = 0
    selection = choose([training, disjoint], [], tiles, "BCDE")
    assert selection["candidate"] == "B"
    assert selection["stock"] == tiles[1]
    assert selection["invalid"] == ["D_0"]
    assert frozen_specs(selection)["Cm"] == ("builder", tiles[1])
    with pytest.raises(ValueError):
        choose([dict(training, split="real")], [], tiles, "BCDE")


def test_strong_requires_both_clocks_and_distinct_groups(tmp_path):
    us = dict(auto=110, A=115, shipped=119, B=90)
    rows = [row(dict.fromkeys(us, None), us, "real", g) for g in range(2, 7)]

    def result():
        write(tmp_path / "raw" / "real_t2_l0.json.gz", rows)
        reduce(tmp_path)
        with (tmp_path / "summary.csv").open() as f:
            return next(
                r
                for r in csv.DictReader(f)
                if r["workload"] == "real_t2" and r["clock"] == "event" and r["arm"] == "B"
            )

    assert result()["strong"] == "True"
    assert float(result()["production_speedup"]) == pytest.approx(110 / 90)
    assert float(result()["speedup"]) == pytest.approx(115 / 90)
    rows[4]["timing"]["samples_us"]["B/graph"]["wall"] = [117] * 50
    assert result()["strong"] == "False"
    rows[4] = rows[0]
    assert result()["strong"] == "False"
