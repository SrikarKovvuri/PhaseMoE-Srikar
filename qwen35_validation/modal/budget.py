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
SERVING = {"screen", "confirm", "replicate", "diagnose", "all"}


def reconcile(previous, runs, current, stage, seconds, gpu):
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
    if requested + protected > min(before, TARGET - spent):
        raise RuntimeError(
            f"Available {before:.3f}, incremental {TARGET - spent:.3f}, "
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
        serving_reserve_usd=round(protected, 6),
        reserved_usd=round(requested, 6),
        estimate_usd=round(requested, 6),
        status="reserved",
    )


class Campaign:
    def __init__(self):
        self.previous = json.loads(LEDGER.read_text())
        self.runs = json.loads(COST.read_text())["runs"] if COST.exists() else []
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
        r = reconcile(self.previous, self.runs, current, stage, seconds, gpu)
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
