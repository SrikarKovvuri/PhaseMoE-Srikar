import pytest

from .budget import reconcile

OLD = {"runs": [{"status": "complete", "estimate_usd": 5.67}], "reserved_or_estimated": 5.67}


def test_incomplete_validation_allows_one_bounded_same_device_recheck():
    rows = [dict(status="failed", stage="validation", estimate_usd=5.51)]
    r = reconcile(OLD, rows, 9.2, "recheck", 900, "h100")
    assert r["reserved_usd"] < r["remaining_before_usd"]
    for history, current, seconds in (
        ([], 9, 900),
        (rows, 13, 900),
        (rows, 9, 901),
        (rows + [dict(r, status="failed")], 9, 120),
    ):
        with pytest.raises(RuntimeError):
            reconcile(OLD, history, current, "recheck", seconds, "h100")


def test_reconciles_once_and_holds_serving_reserve():
    row = reconcile(OLD, [], 4.65, "capture", 500, "h100")
    assert row["remaining_before_usd"] == 7.83 and row["serving_reserve_usd"] == 3
    with pytest.raises(RuntimeError):
        reconcile(OLD, [row], 5, "capture", 500, "h100")
    row.update(status="failed", estimate_usd=1.5)
    assert reconcile(OLD, [row], 8, "confirm", 500, "h100")["remaining_before_usd"] == 5.5
    with pytest.raises(RuntimeError):
        reconcile(OLD, [row], 6, "capture", 900, "h100")
    complete = dict(row, stage="confirm", status="complete")
    follow = reconcile(OLD, [complete], 6, "followup", 900, "h100")
    assert follow["serving_reserve_usd"] == 0
    with pytest.raises(RuntimeError):
        reconcile(OLD, [complete], 6, "followup", 3100, "h100")
    for stage in ("screen", "confirm", "all"):
        with pytest.raises(RuntimeError):
            reconcile(OLD, [row], 13, stage, 600, "h100")
        with pytest.raises(ValueError):
            reconcile(OLD, [row], float("nan"), stage, 600, "h100")


def test_service_receipt_never_relaxes_the_cumulative_limit():
    from .receipt import verify

    r = dict(
        stage="block",
        status="complete",
        start_epoch=100,
        finish_epoch=804,
        estimate_usd=1.073,
        gpu="h100",
    )
    record = dict(
        description="example-block",
        state="stopped",
        tasks="0",
        created_at="1970-01-01 00:01:41+00:00",
        stopped_at="1970-01-01 00:07:00+00:00",
    )
    receipt = dict(start_epoch=100, **verify(r, record, "example"))
    before = reconcile(OLD, [r], 6.0, "screen", 500, "h100")
    after = reconcile(OLD, [r], 6.0, "screen", 500, "h100", receipt)
    assert after["remaining_before_usd"] == before["remaining_before_usd"]
    assert after["phase3_remaining_before_usd"] > before["phase3_remaining_before_usd"]
    with pytest.raises(RuntimeError):
        reconcile(OLD, [r], 13.4, "screen", 500, "h100", receipt)
    with pytest.raises(ValueError):
        verify(r, dict(record, tasks="1"), "example")
    with pytest.raises(ValueError):
        reconcile(OLD, [r], 6, "screen", 500, "h100", dict(receipt, service_ceiling_usd=0))
