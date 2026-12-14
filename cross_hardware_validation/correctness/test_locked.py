from cross_hardware_validation.correctness.locked import mismatch


def test_only_identical_histories():
    a = dict(id="r", tokens=[7, 2, 0], logprobs=[{"7": -0.2}, {"2": -0.7, "5": -0.7}, {}])
    b = dict(id="r", tokens=[7, 5, 0], logprobs=[{"7": -0.4}, {"2": -0.8, "5": -0.6}, {}])
    r = mismatch(a, b)
    assert r["matching_prefix"] == 1 and r["first_token_1based"] == 2
    assert r["stock_gap"] == 0 and r["variant_gap"] > 0
    assert r["max_abs_logprob_delta"] == 0.2
