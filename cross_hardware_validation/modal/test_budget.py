"""The budget gate must fail before creating a new billable app."""

import pytest

from cross_hardware_validation.modal.budget import CAP, OVERHEAD, RATES, check_rates, project


def test_initial_allocations_fit_and_stop():
    entries = []
    for stage, seconds in (
        ("prepare", 720),
        ("l40s_kernel", 720),
        ("l40s_serving", 2600),
        ("h100_kernel", 1080),
        ("h100_serving", 3200),
    ):
        amount = project(entries, stage, seconds, 0)
        entries.append(dict(stage=stage, estimate_usd=amount, status="complete"))
    assert sum(r["estimate_usd"] for r in entries) + OVERHEAD < CAP
    extra = project(entries, "h100_serving", 1500, 0)
    entries.append(dict(stage="h100_serving", estimate_usd=extra, status="complete"))
    with pytest.raises(RuntimeError):
        project(entries, "h100_serving", 3200, 0)
    with pytest.raises(RuntimeError):
        project([], "l40s_kernel", 720, 14)


def test_protected_serving_window():
    with pytest.raises(RuntimeError):
        project([], "h100_kernel", 720, 10)
    with pytest.raises(RuntimeError):
        project([dict(stage="prepare", status="reserved", estimate_usd=0.1)], "l40s_kernel", 360, 0)
    with pytest.raises(ValueError):
        project([], "l40s_kernel", 10000, 0)


def test_live_price_ceiling():
    check_rates(RATES)
    with pytest.raises(RuntimeError):
        check_rates(dict(RATES, gpu_hour_cost_h100=4.30))
    with pytest.raises(RuntimeError):
        check_rates({})
