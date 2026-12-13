"""CPU-only regression for paired denominators, trial weighting and numerical gating."""

import numpy as np

from .analyze import summarize


def test_paired_statistics_and_numerical_gate():
    tags = (
        "default/native",
        "tuned/C",
        "matched/A",
        "matched/C",
        "matched/free_native",
        "tuned/C_parallel",
    )
    selection = {
        "choices": {
            "1": {
                "native": tags[0],
                "candidate": tags[1],
                "ranking": [{"tag": tag, "passed": True} for tag in (tags[0], tags[1], tags[-1])],
            }
        }
    }
    check = dict(
        passed=True,
        slots_exact=True,
        logits_bitwise=True,
        prob_close=True,
        prob_bitwise=True,
        prob_max_abs=0,
        logits_max_abs=0,
        rank8_9_min_gap=1,
        output_bitwise=True,
        schedule="direct",
    )
    rows = []
    for group in range(2, 7):
        key = "/full/graph"
        arm = {tag: {"cfg": {"bm": 16}, "states": [dict(check)]} for tag in tags}
        base = np.tile([10.0, 30.0, 100.0], 17)
        candidate = np.tile([20.0, 10.0, 100.0], 17) * (1.0 / group)
        samples = {
            tag + key: {"event": (candidate if tag == "tuned/C" else base).tolist()} for tag in tags
        }
        samples["matched/free_native" + key] = {"event": (base / 2).tolist()}
        for clocks in samples.values():
            clocks["wall"] = clocks["event"].copy()
        rows.append(
            dict(
                t=1,
                kind="decode",
                group=group,
                arms=arm,
                aliases={"tuned/native": tags[0]},
                timing={"samples_us": samples, "orders": [list(samples)] * len(base)},
            )
        )
    _, summary, _ = summarize(rows, selection, [])

    def find(contrast):
        return next(r for r in summary if r["contrast"] == contrast)

    primary = find("production/selected")
    # Paired ratios are [0.5,3,1] * group. A ratio of sample medians would give 1.5 * group.
    assert primary["speedup"] == 4 and primary["speedup_min"] == 2
    assert np.isclose(primary["speedup_max"], 6) and primary["win"]
    free = find("A/free-native")
    assert free["removal_fraction"] == 0.5
    np.testing.assert_allclose(free["budget_us"], 30 / 1.05 - 15)
    rows[0]["arms"]["tuned/C"]["states"][0].update(slots_exact=False, passed=False)
    _, summary, _ = summarize(rows, selection, [])
    primary = find("production/selected")
    assert not primary["valid"] and not primary["win"] and primary["speedup"] == 4
    assert find("production/eligible-secondary")["candidate"] == "tuned/C_parallel"


if __name__ == "__main__":
    test_paired_statistics_and_numerical_gate()
