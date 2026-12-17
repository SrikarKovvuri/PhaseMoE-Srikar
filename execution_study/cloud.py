"""Two short remote checks. Explicit allowlist for benchmark package, no model weights."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from cross_hardware_validation.modal.launch import runtime

LIMIT = 15.0
WINDOW = 185
OUT = HERE / "results"
LEDGER = OUT / "checks.json"
PINS = {
    "vllm/model_executor/layers/fused_moe/fused_moe.py": "42823bace6b83907529adbe6380ac332862e188a4281565f93b8e6057cdd6d5b",
    "csrc/moe/moe_align_sum_kernels.cu": "25bc4b95922a1f710eda3ff8ee657d0b555dae3f386053c5c47e838d1fa71280",
}


def pack(p):
    paths = [
        "qwen35_validation/results/capture/cases.jsonl",
        "router_generated_schedule/native.py",
        "router_generated_schedule/producers.py",
        "retest_vllm/01_direct_grouped/owner.py",
        "implicit_grouping/03_generalized_owner/reader.py",
        "execution_study/bench.py",
        "execution_study/ops.py",
        "execution_study/ballot.py",
    ]
    paths.extend(
        "execution_study/prior_art/" + f
        for f in ["LICENSE-SGLANG", "sglang_pair.py", "sglang_prior.py", "sglang_single.cu"]
    )
    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for x in paths:
            z.write(ROOT / x, x)
        for x, digest in PINS.items():
            f = Path(os.environ["PHASE_VLLM"]) / x
            assert hashlib.sha256(f.read_bytes()).hexdigest() == digest
            z.write(f, "pinned/" + x)


def build(gpu):
    def worker(deadline):
        import os
        import sys
        import tempfile
        import time
        import zipfile

        with tempfile.TemporaryDirectory() as work:
            with zipfile.ZipFile("/opt/study.zip") as z:
                z.extractall(work)
            name = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
            ).strip()
            if gpu.upper() not in name or "\n" in name:
                raise ValueError(name)
            print(name, flush=True)
            env = dict(
                os.environ, PYTHONPATH=work, PHASE_VLLM=work + "/pinned", OMP_NUM_THREADS="1"
            )
            env["LIBRARY_PATH"] = "/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:" + env.get(
                "LIBRARY_PATH", ""
            )
            env["LD_LIBRARY_PATH"] = "/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
            args = [
                sys.executable,
                "execution_study/bench.py",
                "--out",
                "raw.jsonl",
                "--probe",
                "--prime",
                "0.025",
                "--tokens",
                "8",
                "--geometry",
                "256,2048,512",
                "256,3072,1024",
            ]
            try:
                result = subprocess.run(
                    args,
                    cwd=work,
                    env=env,
                    timeout=max(1, deadline - time.time() - 8),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                code, log = result.returncode, result.stdout
            except subprocess.TimeoutExpired as e:
                code, log = 124, (e.stdout or b"") + b"\nTimeout"
            path = work + "/raw.jsonl"
            raw = open(path, "rb").read() if os.path.exists(path) else b""
            return code, log.decode(errors="replace"), gzip.compress(raw)

    return worker


def launch(gpu, name, archive):
    w = modal.Workspace.from_context()
    rates = {k: float(v) for k, v in dict(w.billing.rates()).items()}
    usd = float(w.billing.summary().metered_cost)
    hourly = (
        rates["gpu_hour_cost_" + gpu] + 4 * rates["cpu_hour_cost"] + 24 * rates["mem_gib_hour_cost"]
    )
    prior = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    assert all(r["status"] != "open" for r in prior)
    cost = sum(r["estimate_upper"] for r in prior)
    reserve = hourly * (WINDOW + 90) / 3600
    if cost + reserve > 1 or max(usd, 13.0916 + cost) + reserve + 0.50 > LIMIT:
        raise RuntimeError(("reservation refused", usd, cost, reserve))
    dest = OUT / (name + ".jsonl.gz")
    if dest.exists():
        raise FileExistsError(dest)
    app = modal.App("phasemoe-competitive-" + gpu, include_source=False)
    f = app.function(
        name="paired",
        image=runtime().add_local_file(archive, "/opt/study.zip"),
        serialized=True,
        gpu="H100!" if gpu == "h100" else "L40S",
        memory=(4096, 24576),
        cpu=(2, 4),
        timeout=WINDOW,
        startup_timeout=60,
        max_containers=1,
        scaledown_window=2,
        single_use_containers=True,
        retries=0,
    )(build(gpu))
    row = dict(
        device=gpu,
        stage=name,
        utc=int(time.time()),
        before_metered=usd,
        hourly_upper=hourly,
        reservation=reserve,
        status="open",
        limit_seconds=WINDOW,
    )
    prior.append(row)

    def save():
        LEDGER.write_text(json.dumps(prior, indent=2) + "\n")

    save()
    started = None
    try:
        with modal.enable_output(), app.run():
            started = time.time()
            call = f.spawn(started + WINDOW)
            try:
                code, log, raw = call.get(timeout=WINDOW + 8)
            except BaseException:
                call.cancel(terminate_containers=True)
                raise
            dest.write_bytes(raw)
            (OUT / (name + ".log")).write_text(log)
            print(log[-1700:])
            if code != 0:
                raise RuntimeError("remote exit " + str(code))
            row["status"] = "complete"
    finally:
        elapsed = 0 if started is None else time.time() - started
        row.update(seconds=elapsed, estimate_upper=hourly * (elapsed + 60) / 3600)
        if row["status"] == "open":
            row["status"] = "failed"
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu", choices=["h100", "l40s"])
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf8")
    sys.stderr.reconfigure(encoding="utf8")
    with tempfile.TemporaryDirectory() as d:
        archive = Path(d) / "study.zip"
        pack(archive)
        launch(args.gpu, args.gpu + ("_recovery" if args.retry else ""), archive)
