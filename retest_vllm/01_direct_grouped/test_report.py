"""Protect within-round ratios, the definition of interaction and five-trial gating."""

import importlib

report = importlib.import_module("retest_vllm.01_direct_grouped.report")


def test_paired_controls_and_interaction():
    values = {
        "N0": [100.0, 100.0, 10.0],
        "NX": [50.0, 100.0, 1.0],
        "F0": [90.0, 85.0, 9.0],
        "FX": [40.0, 60.0, 4.0],
        "prior_router": [80.0, 85.0, 9.0],
    }
    for i, name in enumerate(report.NATIVE):
        values[name] = [v + i for v in values["N0"]]
    samples = {
        name + "/" + mode: {"event": v, "wall": v}
        for name, v in values.items()
        for mode in ("eager", "graph")
    }
    data = {
        "rows": [
            dict(
                kind="decode",
                layer=8,
                group=g,
                step=1,
                timing={"orders": [[], [], []], "samples_us": samples},
            )
            for g in range(2, 7)
        ]
    }
    assert report.pair(data["rows"][0]["timing"], "N0", "NX", "graph", "event")[:2] == (2.0, 9.0)
    delta = report.interactions(data, "N0", "NX", "F0", "FX")
    assert all(r["fused_x_saving_minus_native_x_saving_us"] == 0 for r in delta)
    rows = report.reduce_results(data, [("N0/NX", "N0", "NX")], "FX", lambda k: k == "FX")
    summary = report.summaries(rows)
    assert all(r["target"] for r in summary if r["contrast"] == "N0/NX")
    assert not any(r["target"] for r in summary if r["contrast"] == "best_native")
    total = report.aggregates(rows)
    assert all(r["blocks"] == 5 for r in total)
