"""Conservative shared ledger. Refuse new allocations while a reservation is open."""

import json
import math
import time
from pathlib import Path

from cross_hardware_validation.modal.budget import (
    CAP,
    LEDGER,
    OVERHEAD,
    RATES,
    check_rates,
    hourly,
    write,
)

BASE = Path(__file__).resolve().parents[1]
COST = BASE / "results/cost.json"
TARGET = 6.0
SERVING = {"screen", "confirm", "replicate", "diagnose", "all", "recheck"}


def service_estimate(runs, receipt=None):
    """Use a checked stop timestamp for the incremental target, never for CAP."""
    total = sum(r["estimate_usd"] for r in runs)
    if receipt is None:
        return total
    from .receipt import verify

    (job,) = [
        r for r in runs if r["stage"] == "block" and r["start_epoch"] == receipt["start_epoch"]
    ]
    info = receipt["service_record"]
    checked = verify(job, info, info["description"].removesuffix("-block"))
    if receipt["service_ceiling_usd"] != checked["service_ceiling_usd"]:
        raise ValueError("Service receipt total differs")
    return total - job["estimate_usd"] + checked["service_ceiling_usd"]


def reconcile(previous, runs, current, stage, seconds, gpu, receipt=None):
    rows = previous["runs"]
    if any(r["status"] == "reserved" for r in rows + runs):
        raise RuntimeError("Inspect outstanding reservation before continuing")
    if not math.isfinite(current) or current < 0 or not 90 <= seconds <= 3300:
        raise ValueError("Invalid usage or deadline")
    old = max(sum(r["estimate_usd"] for r in rows), previous["reserved_or_estimated"])
    spent = sum(r["estimate_usd"] for r in runs)
    cumulative = max(old + spent, current)
    before = CAP - OVERHEAD - cumulative
    if gpu not in ("prepare", "h100"):
        raise ValueError(gpu)
    requested = hourly(gpu) * (seconds + 240) / 3600
    protected = max(0, TARGET / 2 - sum(r["estimate_usd"] for r in runs if r["stage"] in SERVING))
    if stage in SERVING or any(
        r["stage"] in ("all", "confirm") and r["status"] == "complete" for r in runs
    ):
        protected = 0
    # The $15 check above always charges the full client window, even when
    # service timestamps show that the GPU had stopped during a disconnect.
    target_spent = max(service_estimate(runs, receipt), current - old)
    target = TARGET
    if stage == "recheck":
        if (
            not any(r["stage"] == "validation" and r["status"] == "failed" for r in runs)
            or any(r["stage"] == stage for r in runs)
            or seconds > 900
        ):
            raise RuntimeError("Only one bounded recheck after incomplete validation")
        # Extra allowance solely for all four serving arms on the same GPU.
        # The original cumulative cap and shutdown reserve remain binding.
        target = 7.20
    if requested + protected > min(before, target - target_spent):
        raise RuntimeError(
            f"Available {before:.3f}, incremental {target - target_spent:.3f}, "
            f"requested {requested:.3f}, protected {protected:.3f}"
        )
    return dict(
        stage=stage,
        gpu=gpu,
        timeout_s=seconds,
        start_epoch=time.time(),
        phase2_usd=round(old, 6),
        metered_before=current,
        remaining_before_usd=round(before, 6),
        phase3_remaining_before_usd=round(target - target_spent, 6),
        phase3_limit_usd=target,
        serving_reserve_usd=round(protected, 6),
        reserved_usd=round(requested, 6),
        estimate_usd=round(requested, 6),
        status="reserved",
    )


class Campaign:
    def __init__(self):
        self.previous = json.loads(LEDGER.read_text())
        self.runs = json.loads(COST.read_text())["runs"] if COST.exists() else []
        file = COST.with_name("receipt_block.json")
        self.receipt = json.loads(file.read_text()) if file.exists() else None
        COST.parent.mkdir(exist_ok=True)

    def save(self):
        estimate = sum(r["estimate_usd"] for r in self.runs)
        prior = self.runs[-1]["phase2_usd"]
        write(
            COST,
            dict(
                cap_usd=CAP,
                phase3_target_usd=TARGET,
                contingency_usd=OVERHEAD,
                rates=RATES,
                phase3_estimated_usd=round(estimate, 6),
                phase3_service_estimated_usd=round(service_estimate(self.runs, self.receipt), 6),
                cumulative_estimate_usd=round(prior + estimate, 6),
                runs=self.runs,
            ),
        )

    def reserve(self, stage, seconds):
        import modal

        ws = modal.Workspace.from_context()
        check_rates(dict(ws.billing.rates()))
        current = float(ws.billing.summary().metered_cost)
        gpu = "prepare" if stage in ("prepare", "prompts") else "h100"
        done = {r["stage"] for r in self.runs if r["status"] == "complete"}
        if stage in done and stage not in ("confirm", "screen", "block", "diagnose"):
            raise RuntimeError("Already complete")
        if gpu != "prepare" and "prepare" not in done:
            raise RuntimeError("Require verified weights and workloads")
        r = reconcile(self.previous, self.runs, current, stage, seconds, gpu, self.receipt)
        self.runs.append(r)
        self.save()
        print("Reserved", r)
        return r

    def close(self, status, elapsed):
        job = self.runs[-1]
        job.update(
            status=status,
            finish_epoch=time.time(),
            allocation_s=round(elapsed, 2),
            estimate_usd=round(hourly(job["gpu"]) * (elapsed + 60) / 3600, 6),
        )
        self.save()
        print("Settlement", job)
