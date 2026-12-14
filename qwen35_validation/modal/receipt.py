"""Record a completed Modal app's service timestamps after a client interruption."""

import argparse
import json
import subprocess
import sys
from datetime import datetime

from cross_hardware_validation.modal.budget import hourly, write

from .budget import COST


def verify(job, record, name):
    if job["status"] != "complete" or record["state"] != "stopped" or int(record["tasks"]):
        raise ValueError("Run has not closed")
    if record["description"] != name + "-" + job["stage"]:
        raise ValueError("Wrong campaign or stage")
    start = datetime.fromisoformat(record["created_at"]).timestamp()
    stop = datetime.fromisoformat(record["stopped_at"]).timestamp()
    if abs(start - job["start_epoch"]) > 10 or not start < stop <= job["finish_epoch"] + 10:
        raise ValueError("App lifetime and ledger disagree")
    seconds = stop - min(start, job["start_epoch"])
    return dict(
        service_record=record,
        allocation_window_s=round(seconds, 2),
        service_ceiling_usd=round(hourly(job["gpu"]) * (seconds + 60) / 3600, 6),
    )


def main():
    from .launch import NAME

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage")
    p.add_argument("app_id")
    a = p.parse_args()
    records = json.loads(
        subprocess.check_output(
            [sys.executable, "-X", "utf8", "-m", "modal", "app", "list", "--json"]
        )
    )
    (record,) = [r for r in records if r["app_id"] == a.app_id]
    runs = json.loads(COST.read_text())["runs"]
    (job,) = [r for r in runs if r["stage"] == a.stage and r["status"] == "complete"]
    selected = {k: record[k] for k in ("description", "state", "tasks", "created_at", "stopped_at")}
    evidence = verify(job, selected, NAME)
    # Keep the public record scoped to our campaign. No other apps or account IDs.
    write(
        COST.with_name(f"receipt_{a.stage}.json"),
        dict(
            stage=a.stage,
            start_epoch=job["start_epoch"],
            client_s=job["allocation_s"],
            client_ceiling_usd=job["estimate_usd"],
            **evidence,
        ),
    )
    print(evidence)


if __name__ == "__main__":
    main()
