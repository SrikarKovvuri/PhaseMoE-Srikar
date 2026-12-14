"""Regenerate tables, checks and plots from recorded data. No GPU or Modal calls."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(name, *args):
    print(name, *args, flush=True)
    subprocess.run(
        [sys.executable, "-m", "cross_hardware_validation." + name, *args],
        cwd=ROOT.parent,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    for device in ("l40s", "h100"):
        folder = ROOT / "results" / device
        for task in ("audit", "reduce", "uncertainty"):
            run("benchmarks.kernel." + task, "--root", folder / "kernel")
        if (folder / "replicate/raw").is_dir():
            run("benchmarks.kernel.replicate", "--out", folder / "replicate", "--audit")
        run(
            "profiling.compare", "--root", folder / "kernel",
            "--out", ROOT / "profiling" / (device + ".json"),
        )
        for study in ("serving", "boundary"):
            trial = folder / study
            if study == "boundary" and not (trial / "manifest.json").is_file():
                continue
            for task in ("reduce", "audit"):
                run("benchmarks.serving." + task, "--root", trial)
    run("profiling.tables")
    if all((ROOT / f"results/{gpu}/replicate/counters/projections.log").exists()
           for gpu in ("h100", "l40s")):
        run("profiling.projections")
    run("correctness.locked")
    run("kernel_tables")
    run("serving_tables")
    if not args.no_plots:
        run("plots.kernel")
        run("plots.serving")


if __name__ == "__main__":
    main()
