"""Fail closed when a new allocation could exceed the project cap, before app.run()."""

import json
import os
import time
from pathlib import Path

CAP = 15.00
OVERHEAD = 1.50  # contingency for image builds, disk, networking and accounting lag
RATES = {
    "cpu_hour_cost": 0.0473,
    "mem_gib_hour_cost": 0.008,
    "gpu_hour_cost_l40s": 1.99,
    "gpu_hour_cost_h100": 4.29,
}
ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results" / "cost.json"


def hourly(gpu):
    # Upper bounds on physical cores and GiB, regardless of actual use.
    return (
        8 * RATES["cpu_hour_cost"]
        + 48 * RATES["mem_gib_hour_cost"]
        + RATES.get("gpu_hour_cost_" + gpu, 0)
    )


def check_rates(rates):
    if any(key not in rates or float(rates[key]) > value for key, value in RATES.items()):
        raise RuntimeError("Review changed workspace rates before launching")


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, path)


def project(entries, stage, seconds, metered):
    gpu = stage.split("_")[0]
    if not 60 <= seconds <= 3300 or gpu not in ("prepare", "l40s", "h100"):
        raise ValueError(stage)
    if any(r["status"] == "reserved" for r in entries):
        raise RuntimeError("Outstanding reservation. Inspect the app before another launch.")
    prior = max(metered, sum(r["estimate_usd"] for r in entries))
    reserve = hourly(gpu) * (seconds + 240) / 3600
    # Until H100 serving finishes, protect a separate serving window for it.
    done = {r["stage"] for r in entries if r["status"] == "complete"}
    future = sum(
        hourly(device) * 1800 / 3600
        for device in ("l40s", "h100")
        if device + "_serving" not in done | {stage}
    )
    if prior + reserve + future + OVERHEAD > CAP:
        raise RuntimeError(
            f"Budget gate closed. Already {prior:.2f}, requested {reserve:.2f}, "
            f"protected {future + OVERHEAD:.2f}"
        )
    return round(reserve, 5)


class Ledger:
    def __init__(self, path=LEDGER):
        self.path = path
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self.entries = json.loads(path.read_text())["runs"] if path.exists() else []

    def save(self):
        used = sum(r["estimate_usd"] for r in self.entries)
        write(
            self.path,
            dict(
                cap_usd=CAP,
                overhead_reserve_usd=OVERHEAD,
                rates=RATES,
                reserved_or_estimated=round(used, 5),
                runs=self.entries,
            ),
        )

    def reserve(self, stage, seconds):
        import modal

        workspace = modal.Workspace.from_context()
        check_rates(dict(workspace.billing.rates()))
        metered = float(workspace.billing.summary().metered_cost)
        amount = project(self.entries, stage, seconds, metered)
        job = dict(
            stage=stage,
            start_epoch=time.time(),
            timeout_s=seconds,
            metered_before=round(metered, 6),
            reserved_usd=amount,
            status="reserved",
            estimate_usd=amount,
        )
        self.entries.append(job)
        self.save()
        print("Reservation", job, flush=True)
        return job

    def close(self, job, status, elapsed=None):
        job["status"] = status
        job["finish_epoch"] = time.time()
        if elapsed is not None:
            job["allocation_window_s"] = round(elapsed, 2)
            # Use the longer client window, including cold start, with an extra minute.
            job["estimate_usd"] = round(
                hourly(job["stage"].split("_")[0]) * (elapsed + 60) / 3600, 5
            )
        self.save()
        print("Settlement", job, flush=True)
