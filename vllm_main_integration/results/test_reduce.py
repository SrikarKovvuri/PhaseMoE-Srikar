"""Protect the native comparison, numerical gate and independent-trial counting."""

import csv
import gzip
import json

import pytest

from vllm_main_integration.results.reduce import read, reduce


def test_paired_strongest_native_and_gate(tmp_path):
    rows = []
    for group in range(2, 7):
        checks = {
            "A": [{"passed": True}],
            "tuned_A": [{"passed": True}],
            "tuned_B": [{"passed": True, "exact_padded": group != 6}],
        }
        samples = {
            arm + "/graph": {"event": [us, us], "wall": [us + 2, us + 2]}
            for arm, us in [("A", 120), ("tuned_A", 110), ("tuned_B", 100)]
        }
        rows.append(
            dict(
                kind="decode",
                layer=0,
                group=group,
                step=1,
                live_t=2,
                executed_t=2,
                occupancy=dict(active=12, singletons=8, tiles=12, pad_fraction=0.9),
                checks=checks,
                first_call_and_capture_s=dict.fromkeys(checks, 0),
                timing={"samples_us": samples},
            )
        )
    archive = tmp_path / "archive.json.gz"

    def save():
        with gzip.open(archive, "wt") as f:
            json.dump({"rows": rows, "status": "complete"}, f)

    # Include an optimistic bound in every row, so the budget output is also exercised.
    for row in rows:
        row["checks"]["free_schedule"] = [{"passed": True}]
        row["first_call_and_capture_s"]["free_schedule"] = 0
        row["timing"]["samples_us"]["free_schedule/graph"] = {
            "event": [115, 115],
            "wall": [117, 117],
        }
    save()
    reduce([archive], {"2": {"winner": "B"}}, tmp_path)

    def records(filename):
        with (tmp_path / filename).open(newline="") as f:
            return list(csv.DictReader(f))

    g = next(
        r
        for r in records("groups.csv")
        if r["contrast"] == "strongest/frozen" and r["clock"] == "event"
    )
    assert float(g["median_speedup"]) == pytest.approx(1.1)
    assert g["eligible"] == "False" and g["pass_every_group"] == "False"
    assert all(
        r["base"] == "tuned_A" for r in records("paired.csv") if r["contrast"] == "strongest/frozen"
    )
    budget = next(
        r for r in records("budgets.csv") if r["clock"] == "event" and r["target"] == "1.05"
    )
    assert float(budget["implementation_budget_us"]) == pytest.approx(120 / 1.05 - 115)
    for row in rows:
        row["group"] = 2
        row["checks"]["tuned_B"][0]["exact_padded"] = True
    save()
    reduce([archive], {"2": {"winner": "B"}}, tmp_path)
    assert all(r["pass_every_group"] == "False" for r in records("groups.csv"))


def test_failed_run_is_excluded(tmp_path):
    p = tmp_path / "failure.json.gz"
    with gzip.open(p, "wt") as f:
        json.dump({"status": "failed", "rows": []}, f)
    with pytest.raises(ValueError, match="Incomplete archive"):
        read(p)
