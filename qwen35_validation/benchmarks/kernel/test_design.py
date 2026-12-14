"""CPU checks for trial units, dispatch boundaries and selection independence."""

import pytest

from .design import collapsed, freeze, layers, occupancy, read, save, tune, useful_tiles
from .patch import supports


def test_safety_contract():
    assert [t for t in range(1, 65) if supports("E", t)] == [2, 4, 8]
    assert [t for t in range(1, 65) if supports("D", t)] == list(range(1, 9))
    for arm in "BCDE":
        assert supports(arm, 8, serving=True)
        assert not supports(arm, 6, serving=True)
        assert not supports(arm, 8, serving=True, width=1024)
        assert not supports(arm, 9, serving=True, eligible_sizes=(9,))
    assert supports("D", 6, serving=True, eligible_sizes=(6, 8))
    assert not supports("E", 6, serving=True, eligible_sizes=(6, 8))
    assert not supports("D", 2, width=256)
    assert not supports("N", 8)


def test_histogram_tile_dimensions_and_distinct_slots():
    tile = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=128)
    o = occupancy([list(range(8))] * 32)
    assert o["histogram"] == {0: 248, 32: 8}
    assert useful_tiles(o, "direct", tile, 512)["row_tiles"] == 256
    assert useful_tiles(o, "owner", tile, 512)["fc1"] == 16 * 8
    assert useful_tiles(o, "grouped", tile, 512)["fc2"] == 16 * 16
    assert useful_tiles(o, "FlashInfer", None, 512) is None
    with pytest.raises(ValueError):
        occupancy([[0] * 8])
    with pytest.raises(ValueError):
        occupancy([[-1] + list(range(7))])
    t8 = occupancy([list(range(8))] * 8)
    assert t8["uniform_prediction"] == pytest.approx(0.1028, abs=0.0001)


def row(times, t=8, group=0):
    return dict(
        t=t,
        group=group,
        split="dev",
        checks=dict.fromkeys(times),
        timing=dict(
            samples_us={
                arm + "/graph": dict(event=[n] * 5, wall=[n] * 5) for arm, n in times.items()
            }
        ),
    )


def test_strictly_development_only():
    tiles = [dict(i=0), dict(i=1)]
    grid = row(dict(A=80, B0=85, B1=90, C0=91, C1=72, D0=73, D1=82, E0=71, E1=74))
    selection = tune([grid], tiles)
    assert selection["configs"] == {"B": tiles[0], "C": tiles[1], "D": tiles[0], "E": tiles[0]}
    t8 = row(dict(A=80, B=90, C=72, D=73, E=71.9))
    t6 = row(dict(A=80, B=90, C=80, D=73, E=72), t=6)
    result = freeze(selection, [t8, t6])
    assert result["candidate"] == result["control"] == "C"
    assert result["eligible_by_arm"] == {"B": [8], "C": [8], "D": [8, 6], "E": [8]}
    with pytest.raises(ValueError):
        tune([dict(grid, split="heldout")], tiles)
    with pytest.raises(ValueError):
        freeze(selection, [t8, dict(t6, split="unseen")])


def test_group_aggregation(tmp_path):
    rows = [row(dict(A=100, C=80)), row(dict(A=110, C=90)), row(dict(A=84, C=81), group=1)]
    data = collapsed(rows)
    file = tmp_path / "rows.json.gz"
    save(file, data)
    assert read(file) == data
    assert data["event"]["group_latency_us"]["C"] == [85, 81]
    assert data["event"]["comparisons"]["A/C"]["wins"] == 2
    assert data["all_groups_both_clocks_1_05"] == []


def test_development_layer_selection():
    data = [dict(layer=i, split="dev", ids=[list(range(8))] * 8) for i in range(40)]
    # Invalid held-out IDs cannot enter representative selection.
    assert layers(data + [dict(layer=11, split="heldout", ids=None)]) == layers(data)
    assert layers(data)["representatives"] == dict(low=0, median=20, high=39)
