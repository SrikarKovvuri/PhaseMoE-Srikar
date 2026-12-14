import pytest

from .budget import reconcile

OLD = {"runs": [{"status": "complete", "estimate_usd": 5.67}], "reserved_or_estimated": 5.67}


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
