"""Offline regression test using the published complete-block benchmark, no CUDA."""

import json
from pathlib import Path

import pytest

from qwen35_validation.benchmarks.kernel.design import (
    PRIMARY,
    collapsed,
    freeze,
    read,
    tune,
)

ROOT = Path(__file__).resolve().parent / "results"


def data(path):
    return [read(f) for f in sorted(path.glob("*.json.gz"))]


def test_recreate_frozen_choice_from_development():
    folder = ROOT / "block/heldout"
    if not (folder / "tuning.json").is_file():
        pytest.skip("Awaiting development sweep")
    choice = read(ROOT / "block/selection.json")
    dev = data(folder / "development")
    grid = data(folder / "grid")
    assert len(dev) == 20 and len(grid) == 4
    assert all(r["split"] == "dev" and r["passed"] for r in dev + grid)
    assert len(choice["grid"]) <= 8
    rebuilt = freeze(tune(grid, choice["grid"]), dev)
    assert rebuilt["configs"] == choice["configs"]
    assert rebuilt["eligible_by_arm"] == choice["eligible_by_arm"]
    assert rebuilt["candidate"] == choice["candidate"]


def test_trials_link_to_captured_requests():
    folder = ROOT / "block/heldout"
    if not (folder / "status.json").is_file():
        pytest.skip("Awaiting held-out replay")
    index = [json.loads(s) for s in (ROOT / "capture/cases.jsonl").read_text().splitlines()]
    captured = {(r["group"], r["layer"], r["step"]): r for r in index if r["split"] == "heldout"}
    assert len(captured) == 800
    cases = data(folder / "natural")
    for row in cases:
        obs = captured[row["group"], row["layer"], row["step"]]
        assert row["source"] == obs["request_ids"] and row["ids"] == obs["ids"]
        assert all(c["capture"]["ordered_ids_exact"] for c in row["checks"].values())
    primary = [r for r in cases if r["layer"] in PRIMARY]
    assert len(primary) == 100
    replay = collapsed(primary)
    published = read(folder / "primary.json")
    for clock in ("event", "wall"):
        for pair, values in replay[clock]["comparisons"].items():
            actual = published[clock]["comparisons"][pair]
            assert values["group_speedup"] == pytest.approx(actual["group_speedup"])
    assert replay["all_groups_both_clocks_1_05"] == published["all_groups_both_clocks_1_05"]
