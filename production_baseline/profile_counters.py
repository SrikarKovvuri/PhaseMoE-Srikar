"""Run the installed Nsight Compute CLI and retain its output, including permission failures."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ncu", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    args = [
        str(a.ncu),
        "--profile-from-start",
        "off",
        "--kernel-name",
        "regex:^_(gate_up|down|combine)$",
        "--launch-count",
        "3",
        "--csv",
        "--metrics",
        "dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active",
        sys.executable,
        str(Path(__file__).with_name("counter_probe.py")),
    ]
    version = subprocess.run(
        [str(a.ncu), "--version"], check=True, text=True, capture_output=True
    ).stdout
    completed = subprocess.run(args, text=True, capture_output=True)
    with a.output.open("x") as artifact:
        json.dump(
            dict(
                version=version.strip(),
                command=args,
                returncode=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
            ),
            artifact,
            indent=2,
        )
        artifact.write("\n")
    print(completed.returncode, completed.stdout[-1500:], completed.stderr[-1200:])


if __name__ == "__main__":
    main()
