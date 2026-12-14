from cross_hardware_validation.correctness import locked
from cross_hardware_validation.correctness.locked import mismatch


def test_only_identical_histories():
    a = dict(id="r", tokens=[7, 2, 0], logprobs=[{"7": -0.2}, {"2": -0.7, "5": -0.7}, {}])
    b = dict(id="r", tokens=[7, 5, 0], logprobs=[{"7": -0.4}, {"2": -0.8, "5": -0.6}, {}])
    r = mismatch(a, b)
    assert r["matching_prefix"] == 1 and r["first_token_1based"] == 2
    assert r["stock_gap"] == 0 and r["variant_gap"] > 0
    assert r["max_abs_logprob_delta"] == 0.2


def test_ignore_route_changes_after_divergence(monkeypatch):
    def outputs(folder, arm, key):
        token = 1 if arm == "stock" else 2
        row = dict(id="r", tokens=[1, token, 1], logprobs=[{"1": 0}, {str(token): 0}, {}])
        return {"requests": [row, row]}

    def trace(folder, arm, key):
        return dict(
            routes=[
                dict(
                    step=i,
                    layer=0,
                    phase="decode",
                    live=2,
                    executed=2,
                    ids=[[1, 2], [3, 5 if arm == "stock" or i == 1 else 7]],
                )
                for i in (1, 2)
            ]
        )

    monkeypatch.setattr(locked, "validate_trial", lambda *args: None)
    monkeypatch.setattr(locked, "outputs", outputs)
    monkeypatch.setattr(locked, "trace", trace)
    for _, summary in locked.inspect(locked.ROOT / "gpu" / "boundary", "phase"):
        assert summary["same_trace"] and summary["last_comparable_step"] == 1
        assert summary["rows"] == summary["exact"] == 2
