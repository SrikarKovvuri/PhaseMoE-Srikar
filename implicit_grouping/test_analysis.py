"""CPU contracts for routing, paired reductions and the static-policy comparison."""

from importlib import import_module

import pytest

from implicit_grouping.benchmarks.evidence import summarize as policies
from implicit_grouping.benchmarks.reduce import compare, summarize

routes = import_module("implicit_grouping.02_configuration_sweep.routes")


@pytest.mark.parametrize("experts", [64, 128, 256])
@pytest.mark.parametrize("tokens", [1, 2, 4, 8, 16])
def test_routes(experts, tokens):
    for family in routes.families(experts, tokens):
        ids = routes.routes(experts, tokens, family, 201)
        assert ids != routes.routes(experts, tokens, family, 101)
        assert len(ids) == tokens and all(len(set(row)) == len(row) == 8 for row in ids)
        occ = routes.occupancy(ids, experts)
        assert occ["tiles"] == occ["active"] == len(set(sum(ids, [])))
        assert occ["padding"] == 16 * occ["tiles"] - 8 * tokens
        assert sum(occ["histogram"]) == experts
        assert sum(n * count for n, count in enumerate(occ["histogram"])) == 8 * tokens
        if family in ("disjoint", "identical"):
            assert occ["active"] == (8 * tokens if family == "disjoint" else 8)


def test_exact_overlap_and_invalid_routes():
    for shared in range(9):
        ids = routes.routes(64, 2, f"overlap_{shared}", 5)
        assert routes.occupancy(ids, 64)["duplicates"] == shared
    with pytest.raises(ValueError):
        routes.routes(64, 16, "disjoint", 201)
    for bad in ([[0, 0]], [[0, -1]], [[0, 64]]):
        with pytest.raises(ValueError):
            routes.occupancy(bad, 64)


def test_strongest_unmodified_ignores_free_and_invalid():
    times = {
        "shipped": 120,
        "tuned_A": 80,
        "prior_A": 108,
        "tuned_direct": 109,
        "free": 35,
        "tuned_grouped": 104,
        "tuned_builder": 94,
        "tuned_owner": 100,
    }
    row = {
        "timing": {"samples_us": {k + "/graph": {"event": [v, v]} for k, v in times.items()}},
        "checks": {k: [{"passed": True}, {"passed": k != "tuned_A"}] for k in times},
    }
    out = compare(row, "event", "grouped")
    assert out["best_native_over_owner"] == pytest.approx(1.08)
    assert out["best_previous"] == 94
    assert out["static"] == 104 and out["oracle"] == 100
    assert "tuned_A" not in out


def test_require_both_clocks_and_five_distinct_groups():
    rows = [
        dict(
            run="real",
            experts=64,
            tokens=2,
            family="decode",
            layer=0,
            group=g,
            clock=c,
            rounds=50,
            active=13,
            path="direct",
            tuned_owner=100,
            tuned_A=106,
            best_native_over_owner=1.06,
        )
        for g in range(5)
        for c in ("event", "wall")
    ]
    assert all(r["confirmed"] for r in summarize(rows))
    rows[-1]["best_native_over_owner"] = 1.049
    assert all(r["both_passes"] == 4 for r in summarize(rows))
    rows[-1]["best_native_over_owner"] = 1.06
    assert not any(r["confirmed"] for r in summarize(rows[:8] + rows[:2]))


def test_policy_uses_ratio_of_sums_and_each_shapes_available_tile():
    rows = [
        dict(clock="event", best_native=100, owner=99, tuned_owner=80),
        dict(clock="event", best_native=120, owner=120),
    ]
    (result,) = policies("test", rows)
    assert result["owner"] == 100 and result["vs_owner"] == pytest.approx(1.1)
