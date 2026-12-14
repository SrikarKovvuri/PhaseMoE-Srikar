"""Record driver-reported clock limits alongside a local sequence of GPU experiments."""

import argparse
import subprocess
import time
from pathlib import Path

FIELDS = [
    "timestamp",
    "pstate",
    "clocks.sm",
    "power.draw",
    "temperature.gpu",
    "clocks_event_reasons.active",
    "clocks_event_reasons.sw_power_cap",
    "clocks_event_reasons.hw_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown",
    "clocks_event_reasons.sw_thermal_slowdown",
    "clocks_event_reasons.hw_power_brake_slowdown",
    "clocks_event_reasons_counters.sw_power_cap",
    "clocks_event_reasons_counters.hw_thermal_slowdown",
    "clocks_event_reasons_counters.sw_thermal_slowdown",
]


def record(output, until, seconds):
    start = time.monotonic()
    with output.open("x", encoding="utf8", newline="\n") as log:
        with subprocess.Popen(
            ["nvidia-smi", "--query-gpu=" + ",".join(FIELDS), "--format=csv", "--loop=5"],
            stdout=subprocess.PIPE,
            text=True,
        ) as sampler:
            try:
                for line in sampler.stdout:
                    log.write(line)
                    log.flush()
                    if (until and until.is_file()) or time.monotonic() - start >= seconds:
                        break
            finally:
                sampler.terminate()
                sampler.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--until", type=Path, help="Stop once the named final artifact exists")
    p.add_argument("--seconds", type=int, default=3600)
    a = p.parse_args()
    record(a.out, a.until, a.seconds)
