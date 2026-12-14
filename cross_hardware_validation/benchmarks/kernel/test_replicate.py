from cross_hardware_validation.benchmarks.kernel.replicate import BANK, paired


def test_repeat_natural_seed_groups_require_both_clocks():
    all_seeds = [i for values in BANK.values() for i in values]
    assert len(set(all_seeds)) == len(all_seeds) == 40
    rows = []
    for i in range(25):
        data = {
            key + "/graph": {"event": [100.0], "wall": [105.0]}
            for key in ("Bm", "Cm", "Dm", "D")
        }
        data["A/graph"] = {"event": [110.0], "wall": [105.0 if i < 5 else 120.0]}
        rows.append(dict(specs={"A": []}, timing=dict(samples_us=data)))
    for row in paired(rows, "uniform"):
        assert row["groups_passing_both"] == 4
        assert row["cases"] == 25
