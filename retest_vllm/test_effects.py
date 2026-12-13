from .effects import fixed_mix, four_cell


def test_interaction_and_fixed_mix():
    samples = {
        k: {"event": v}
        for k, v in {
            "N": [100, 110, 90],
            "NX": [90, 95, 87],
            "F": [72, 70, 68],
            "FX": [70, 69, 65],
        }.items()
    }
    result = four_cell(samples, "N", "NX", "F", "FX", "event")
    assert result["N0/NX"]["saved_us"] == 10
    assert result["F0/FX"]["saved_us"] == 2
    assert result["interaction_us"] == -8
    assert result["NX/FX"]["saved_us"] == 22
    assert fixed_mix([(100, 50, 1), (10, 10, 2)]) == 120 / 70
