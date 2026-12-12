"""Raw paired measurements. All input changes finish before the measured region."""

import gzip
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median

import torch
import triton
from block_runtime import ROOT
from common import TelemetryLog, setup, telemetry


def graph(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


def paired(functions, seed, n=24, warm=5, before=None):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    end.synchronize()
    for j in range(warm):
        if before:
            before(j)
        for fn in functions.values():
            fn()
    torch.cuda.synchronize()
    rng = random.Random(seed)
    samples = {k: {m: [] for m in ("event", "wall", "submit")} for k in functions}
    orders = []
    for j in range(n):
        order = list(functions)
        rng.shuffle(order)
        orders.append(order)
        for k in order:
            if before:
                before(j)
                torch.cuda.synchronize()
            tic = time.perf_counter_ns()
            start.record()
            t0 = time.perf_counter_ns()
            functions[k]()
            t1 = time.perf_counter_ns()
            end.record()
            end.synchronize()
            samples[k]["wall"].append((time.perf_counter_ns() - tic) / 1000)
            samples[k]["submit"].append((t1 - t0) / 1000)
            samples[k]["event"].append(start.elapsed_time(end) * 1000)
    return {"orders": orders, "samples_us": samples}


def med(row, key, clock="event"):
    return median(row["samples_us"][key][clock])


def load(path):
    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as f:
        return json.load(f)


@contextmanager
def runfile(path, kind):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    setup()
    data = {
        "kind": kind,
        "argv": sys.argv,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_lf_sha256": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for folder in ("block_study", "direct_indexed", "metadata_fusion", "adaptive_execution")
            for p in (ROOT / folder).iterdir()
            if p.suffix in {".cu", ".py"}
        },
        "gpu_before": telemetry(),
        "platform": platform.platform(),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "rows": [],
        "status": "running",
    }
    with TelemetryLog(path.with_suffix(".telemetry.csv")):
        try:
            yield data
            data["status"] = "complete"
        except Exception as exc:
            data["error"] = repr(exc)
            data["status"] = "failed"
            raise
        finally:
            data["gpu_after"] = telemetry()
            with gzip.open(path, "xt") as f:
                json.dump(data, f, allow_nan=False)


def init_call(fn):
    torch.cuda.synchronize()
    t = time.perf_counter_ns()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - t) / 1000
