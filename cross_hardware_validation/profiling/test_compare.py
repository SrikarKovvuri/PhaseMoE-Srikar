"""CPU checks for replay history and the Nsight permission boundary."""

from types import SimpleNamespace

from cross_hardware_validation.profiling import counters
from cross_hardware_validation.profiling.compare import previous


def test_previous_resets_per_case_and_crosses_rounds():
    r = {
        "launch_from_dispatch": {"A": {"path": "direct"}, "D": {"path": "implicit"}},
        "timing": {
            "orders": [["A/graph", "auto/graph", "D/graph"], ["A/graph", "D/graph", "auto/graph"]],
            "samples_us": {
                "A/graph": {"event": [2, 3]},
                "D/graph": {"event": [4, 5]},
                "auto/graph": {"event": [6, 7]},
            },
        },
    }
    assert previous(r) == {
        "A": {"implicit": [3]},
        "D": {"auto": [4], "direct": [5]},
        "auto": {"direct": [6], "implicit": [7]},
    }


def test_missing_permission_never_launches_target(tmp_path, monkeypatch):
    def denied(cmd, seconds, log):
        assert "--target" not in cmd
        log.write_text("==ERROR== ERR_NVGPUCTRPERM")
        return 1

    monkeypatch.setattr(counters.shutil, "which", lambda name: "ncu")
    monkeypatch.setattr(counters, "invoke", denied)
    result = counters.collect(SimpleNamespace(out=tmp_path, snapshot=tmp_path))
    assert result == "ERR_NVGPUCTRPERM"
    assert not (tmp_path / "counters" / "targets.json").exists()
