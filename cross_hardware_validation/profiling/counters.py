"""Time-bounded Nsight Compute permission probe and untimed T2 projection counters."""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from cross_hardware_validation.benchmarks.kernel.design import read, write

METRICS = (
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_sector_hit_rate.pct",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
)


def diagnostic(a):
    import torch

    from cross_hardware_validation.benchmarks.kernel.design import frozen_specs
    from cross_hardware_validation.benchmarks.kernel.device import Bundle
    from cross_hardware_validation.benchmarks.kernel.run import states
    from implicit_grouping.benchmarks.arms import Experiment

    source = a.out / "selection.json"
    if not source.is_file():
        source = a.out.parent / "kernel" / "selection.json"
    specs = frozen_specs(read(source))
    trace = a.out / "counters"
    with torch.inference_mode():
        bundle = Bundle(a.snapshot, 64, 0, trace / "factory.json")
        # Triton only. On Hopper this can be a controlled comparison.
        with bundle.model.context(2):
            sequence = []
            for group in (2, 6):
                x = states("templated", "decode", 2, group, 0)[0]
                for arm in ("A", "Bm", "Dm"):
                    if arm not in specs:
                        continue
                    tag, cfg = specs[arm]
                    exp = Experiment(bundle.model, x, tag, cfg)
                    with exp.active():
                        for _ in range(4):
                            exp.forward()
                    if arm == "Dm" and not exp.use_owner:
                        raise RuntimeError("Implicit grouping fell back")
                    _, _, ids = exp.native_route()
                    sequence.append((group, arm, ids.tolist(), exp))
            write(
                trace / "targets.json",
                [dict(group=g, arm=k, ids=ids, order=["FC1", "FC2"]) for g, k, ids, _ in sequence],
            )
            for _, _, _, exp in sequence:
                with exp.active():
                    for _ in range(3):
                        exp.forward()
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    exp.forward()
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()


def invoke(cmd, seconds, log):
    with log.open("w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=max(seconds, 0.1))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait(timeout=0.5)
            return "timeout"


def collect(a):
    start = time.monotonic()
    output = a.out / "counters"
    output.mkdir(parents=True, exist_ok=True)
    ncu = shutil.which("ncu")
    limit = 100 if a.out.name == "counters" else 26
    info = dict(ncu=ncu, metrics=METRICS, time_limit_s=limit)
    try:
        if not ncu:
            return "ncu missing"
        common = [ncu, "--clock-control", "none", "--cache-control", "none", "--csv"]
        probe = [
            *common,
            "--metrics",
            METRICS[0],
            "--launch-count",
            "1",
            sys.executable,
            "-c",
            "import torch; torch.ones(1024,device='cuda'); torch.cuda.synchronize()",
        ]
        log = output / "permission.log"
        info["probe_exit"] = invoke(probe, 8, log)
        text = log.read_text(errors="replace")
        if "ERR_NVGPUCTRPERM" in text:
            return "ERR_NVGPUCTRPERM"
        if info["probe_exit"] or METRICS[0] not in text:
            return "permission probe inconclusive"
        target = [
            *common,
            "--metrics",
            ",".join(METRICS),
            "--profile-from-start",
            "off",
            "--kernel-name",
            "regex:fused_moe_kernel",
            "--launch-count",
            "12",
            sys.executable,
            "-m",
            "cross_hardware_validation.profiling.counters",
            "--snapshot",
            str(a.snapshot),
            "--out",
            str(a.out),
            "--target",
        ]
        info["command"] = target
        path = output / "projections.log"
        info["target_exit"] = invoke(target, limit - (time.monotonic() - start), path)
        if info["target_exit"] or METRICS[0] not in path.read_text(errors="replace"):
            return "incomplete"
        return "inspect projections.log"
    except Exception as exc:
        info["error"] = repr(exc)
        return "unavailable"
    finally:
        info["elapsed_s"] = time.monotonic() - start
        write(output / "run.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--target", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.target:
        diagnostic(a)
    else:
        status = collect(a)
        write(a.out / "counters/status.json", dict(status=status))
        print("Hardware counters", status)
