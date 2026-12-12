"""Sample driver throttle flags, clocks, power and memory while a raw run is in flight."""

import argparse
import subprocess
import time
from pathlib import Path

FIELDS = (
    "timestamp,pstate,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,"
    "memory.used,memory.free,clocks_event_reasons.sw_power_cap,"
    "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown"
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--until", type=Path, required=True, help="Stop when the raw result file appears"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with args.output.open("x") as stream:
        stream.write(FIELDS + "\n")
        deadline = time.monotonic() + 3600
        while not args.until.exists() and time.monotonic() < deadline:
            sample = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=" + FIELDS, "--format=csv,noheader,nounits"],
                text=True,
                timeout=15,
            )
            stream.write(sample)
            stream.flush()
            time.sleep(1)


if __name__ == "__main__":
    main()
