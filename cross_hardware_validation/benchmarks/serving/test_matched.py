"""A difference between backends must not be mistaken for a grouping error."""

from types import SimpleNamespace

import pytest

from cross_hardware_validation.benchmarks.serving import matched
from cross_hardware_validation.benchmarks.serving.common import write


def test_controlled_arm_cannot_enter_on_automatic_agreement_alone(tmp_path):
    choice = tmp_path / "selection.json"
    write(choice, {"controlled": True, "supported": True, "candidate": "C", "configs": {"D": {}}})
    a = SimpleNamespace(selection=choice, out=tmp_path / "serving", seconds=2000)
    study = matched.Matched(a)
    answers = {
        "stock": {"stock": True},
        "tuned": {"stock": False, "tuned": True},
        "phase": {"stock": True, "tuned": False},
        "D": {"stock": False, "tuned": True},
    }
    study.check = answers.get
    trial = study.prepare()
    assert trial["arms"] == ["stock", "tuned", "D"]
    assert study.session["primary"] == "D"
    assert len(trial["trials"]) == 3
    answers["D"]["tuned"] = False
    with pytest.raises(RuntimeError, match="No active candidate"):
        study.prepare()


def test_unstable_reference_stops_timing(tmp_path):
    f = tmp_path / "selection.json"
    write(f, {"controlled": True, "candidate": "D"})
    study = matched.Matched(SimpleNamespace(selection=f, out=tmp_path / "s", seconds=1800))
    study.check = lambda arm: {arm: False}
    with pytest.raises(RuntimeError, match="unstable"):
        study.prepare()
