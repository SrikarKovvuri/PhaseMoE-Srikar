from cross_hardware_validation.benchmarks.serving.boundary import locked, manifest


def test_supplement_uses_four_distinct_pairs_and_five_timed_repetitions():
    rows = [row for p in locked() for row in p["requests"]]
    assert len({r["text"] for r in rows}) == len(rows) == 8
    assert {r["n"] for r in rows} == {128}
    study = manifest(["stock", "minimal", "D"], {})
    assert len(study["trials"]) == 5
    assert all(list(v) == ["decode_c2"] for v in study["trials"].values())
    assert sum(len(reps) for arm, reps in study["launches"] if arm == "stock") == 5
