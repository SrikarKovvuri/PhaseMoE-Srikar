"""Sequential serving measurements on an already-allocated, fully staged worker."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from cross_hardware_validation.benchmarks.serving.common import read, write

from ...integrations.bridge import remaining
from ...workloads.prepare import load_inputs
from .plan import freeze, rank_screen
from .reduce import reduce


def launch(args, folder, name, job):
    path = folder / "deployments" / (name + ".json")
    if path.exists() and read(path).get("complete"):
        return read(path)
    allowance = remaining() - 12
    if allowance < 30:
        raise TimeoutError("Insufficient launch allowance before PHASE_DEADLINE")
    write(folder / "jobs" / (name + ".json"), dict(job, name=name))
    print("serving", folder.name, name, "time left", round(allowance, 1), flush=True)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "qwen35_validation.benchmarks.serving.worker",
        "--folder",
        str(folder),
        "--model",
        str(args.model),
        "--inputs",
        str(args.inputs),
        "--name",
        name,
    ]
    start = time.monotonic()
    result = {"job": name, "start": time.time(), "state": "started"}
    log = folder / "attempts" / f"{name}-{int(result['start'])}.json"
    write(log, result)
    try:
        proc = subprocess.run(
            cmd, timeout=allowance if allowance != float("inf") else None, check=True
        )
        result.update(exit=proc.returncode, state="finished")
        return read(path)
    except subprocess.CalledProcessError as e:
        result.update(exit=e.returncode, state="failed")
        raise
    except subprocess.TimeoutExpired:
        result["state"] = "deadline"
        raise
    finally:
        result["seconds"] = time.monotonic() - start
        write(log, result)


def decide(args, stage, selection):
    screen = args.out / "screen"
    if stage == "screen":
        return ["A", *(a for a in "BCDE" if a in selection["configs"])]
    prev = read(screen / "manifest.json")
    if prev["selection"] != selection:
        raise ValueError("Frozen selection changed")
    choice = read(screen / "choice.json")
    if choice != rank_screen(screen):
        raise ValueError("Development selection does not replay")
    primary = choice["primary"]
    if not primary:
        raise ValueError("No correct screened C/D/E path")
    arms = ["A"]
    if not choice["exact"][primary]:
        arms.append("B")
    arms.append(primary)
    if stage in ("replicate", "recheck"):
        if args.secondary == "yes" and choice["secondary"]:
            arms.append(choice["secondary"])
        if stage == "recheck":
            if arms != list("ABDE"):
                raise ValueError("Recheck needs both reference deployments and both finalists")
            return list("ABED")
        return arms
    secondary = choice["secondary"]
    if secondary and len(arms) == 2 and args.secondary != "no":
        # A five-trial third arm costs two extra worker starts. Preserve
        # independent allocation time when the caller supplies a tight limit.
        starts = [read(f)["startup_s"] for f in (screen / "deployments").glob("*.json")]
        allowance = 6 * median(starts) + 650
        if args.secondary == "yes" or remaining() > allowance:
            arms.append(secondary)
    return arms


def run(args, stage):
    folder = args.out / stage
    selection = read(args.selection)
    path = folder / "manifest.json"
    arms = read(path)["arms"] if path.exists() else decide(args, stage, selection)
    m = freeze(folder, stage, load_inputs(args.inputs), args, selection, arms)
    for idx, entry in enumerate(m["deployments"]):
        arm = entry["variant"]
        first = 0 in entry["reps"]
        name = f"{idx:02}_{arm}"
        job = dict(entry, diagnostic=False, probe=first and arm != "noise")
        try:
            rec = launch(args, folder, name, job)
        except subprocess.CalledProcessError:
            if stage != "screen" or arm == "A":
                raise
            print("deployment failed", name, "preserving evidence", flush=True)
            continue
        if not rec["admitted"] and (stage != "screen" or arm == "A"):
            raise RuntimeError(f"Gate rejected {arm}")
    if stage == "screen":
        choice = rank_screen(folder)
        write(folder / "choice.json", choice)
        print("choice", choice, flush=True)
    else:
        choice = read(args.out / "screen" / "choice.json")
        primary = choice["primary"]
        starts = [read(f)["startup_s"] for f in (folder / "deployments").glob("*.json")]
        if args.diagnostics == "yes" or (
            args.diagnostics == "auto" and remaining() > median(starts) * 1.3 + 55
        ):
            job = dict(arm=primary, variant=primary, reps=[], diagnostic=True, probe=True)
            launch(args, folder, "operator_" + primary, job)
    return choice


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("/weights/model"))
    p.add_argument("--inputs", type=Path, default=Path("/weights/prompts/inputs.json"))
    p.add_argument("--selection", type=Path, default=Path("/out/block/selection.json"))
    p.add_argument("--out", type=Path, default=Path("/out/serving"))
    p.add_argument(
        "--stage",
        choices=("screen", "confirm", "replicate", "recheck", "all", "diagnose"),
        required=True,
    )
    p.add_argument("--memory", type=float, default=0.945)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--batch-tokens", type=int, default=2048)
    p.add_argument("--capacity", type=int, default=16)
    p.add_argument("--capture-sizes", type=int, nargs="+", default=[1, 2, 4, 6, 8, 16])
    p.add_argument("--secondary", choices=("auto", "yes", "no"), default="auto")
    p.add_argument("--diagnostics", choices=("auto", "yes", "no"), default="auto")
    args = p.parse_args()
    if args.capacity < 8 or 8 not in args.capture_sizes or args.length < 768:
        p.error("At least eight sequence slots, T8 capture and 768 context tokens are needed")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    if args.stage == "diagnose":
        folder = args.out / "confirm"
        if not (folder / "manifest.json").exists():
            folder = args.out / "screen"
        primary = read(args.out / "screen" / "choice.json")["primary"]
        if not primary:
            raise ValueError("No screened path for operator diagnostics")
        job = dict(arm=primary, variant=primary, reps=[], diagnostic=True, probe=True)
        launch(args, folder, "operator_" + primary, job)
        reduce(folder)
        return
    for stage in ("screen", "confirm") if args.stage == "all" else (args.stage,):
        try:
            choice = run(args, stage)
            if not choice["primary"]:
                print("No correct path for confirmation", flush=True)
                break
        finally:
            if (args.out / stage / "manifest.json").is_file():
                reduce(args.out / stage)


if __name__ == "__main__":
    main()
