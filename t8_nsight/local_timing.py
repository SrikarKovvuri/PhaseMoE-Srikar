"""Unprofiled CUDA Graph timings for the same inputs used in local.py."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
from unittest.mock import patch

from t8_nsight.local import target
from t8_parity import fused
from vllm_main_integration.benchmarks.timing import Timed, paired
import torch


def telemetry():
    query = "name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw"
    return subprocess.check_output(["nvidia-smi", "--query-gpu="+query,
                                    "--format=csv,noheader"], text=True).strip()


def measure(x, packed, w2, p, ids, outputs, cfg, arms, active):
    jobs = {}
    for arm, kernel in arms:
        out = torch.empty_like(x)

        def run(out=out):
            fused.execute(x, packed, w2, p, ids, out, cfg)
            return out

        with patch.object(fused, "_expert", kernel):
            jobs[arm] = Timed(run)
        assert torch.equal(jobs[arm].output.view(torch.int16), outputs[arm].view(torch.int16))
    for trial in range(3):
        seed = 103900 + 10*active + trial
        before = telemetry()
        for _ in range(12):
            for job in jobs.values():
                job.graph.replay()
        torch.cuda.synchronize()
        samples = paired(jobs, seed, 71, eager=False)
        after = telemetry()
        for arm, job in jobs.items():
            assert torch.equal(job.output.view(torch.int16), outputs[arm].view(torch.int16))
        yield dict(active=active, trial=trial, seed=seed, before=before, after=after,
                   exact=True, stats=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as f:
        def save(*inputs):
            for data in measure(*inputs):
                print(json.dumps(data, allow_nan=False), file=f, flush=True)
                times = {k:round(median(v["event"]),2)
                         for k,v in data["stats"]["samples_us"].items()}
                print(data["active"],data["trial"],times,flush=True)
        target(timing=save)
