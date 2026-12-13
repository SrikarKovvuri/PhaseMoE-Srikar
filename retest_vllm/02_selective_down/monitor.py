"""Record WSL-visible laptop sensor samples until a running benchmark process exits."""

import argparse
import subprocess
import time
from pathlib import Path

FIELDS = "timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu"


def main(pid, path):
    smi = "/usr/lib/wsl/lib/nvidia-smi"
    command = [smi, "--query-gpu=" + FIELDS, "--format=csv,noheader,nounits"]
    with path.open("x", encoding="utf-8", buffering=1) as f:
        f.write(FIELDS + "\n")
        while Path("/proc", str(pid)).exists():
            f.write(subprocess.check_output(command, text=True).strip() + "\n")
            time.sleep(0.5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pid", type=int)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.pid, a.output)
