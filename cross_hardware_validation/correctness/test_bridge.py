"""CPU-only deployment policy checks. No vLLM import or remote calls."""

import json
import os

import pytest

from cross_hardware_validation.integrations.bridge import EXTENSION, KEY, configure


@pytest.fixture()
def selection(monkeypatch):
    monkeypatch.setenv(KEY, "")
    stock = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=64)
    tile = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=128)
    return dict(
        stock=stock,
        tile=tile,
        candidate="E",
        supported=True,
        configs={"B": tile, "C": stock, "D": stock, "E": tile},
    )


@pytest.mark.parametrize(
    ("variant", "action", "tile"),
    [
        ("stock", "stock", None),
        ("tuned", "A", "stock"),
        ("phase", "E", "tile"),
        ("minimal", "B", "stock"),
        ("B", "B", "tile"),
        ("D", "D", "stock"),
    ],
)
def test_isolated_selection(variant, action, tile, selection, tmp_path):
    assert configure(variant, selection, tmp_path, True) == EXTENSION
    config = json.loads(os.environ[KEY])
    assert config["tile"] == (selection[tile] if tile else None)
    assert config["action"] == action
    assert config["diagnostic"] is True
    # The worker sees only serialized public configuration.
    selection["stock"]["BLOCK_SIZE_M"] = 1
    assert json.loads(os.environ[KEY]) == config


def test_reject_invalid_selection(selection, tmp_path):
    for changes in [
        dict(candidate="not-a-candidate"),
        dict(supported=False),
        dict(tile={"BLOCK_SIZE_M": 1}),
        dict(tile={"BLOCK_SIZE_M": 16, "SPLIT_K": 2}),
    ]:
        with pytest.raises(ValueError):
            configure("phase", dict(selection, **changes), tmp_path)
    with pytest.raises(ValueError):
        configure("unknown", selection, tmp_path)
