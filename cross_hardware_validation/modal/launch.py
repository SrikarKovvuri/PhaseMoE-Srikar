"""Sequential, bounded Modal invocations. Run as a module from the repository root."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import modal

from .budget import ROOT, Ledger

PIN = "349acd674cd14ca3e41774ebf9e6b134bb35bd07"
WHEEL = "vllm-0.35.0rc1.dev914%2Bg349acd674-cp311-abi3-manylinux_2_28_x86_64.whl"
SHA = "bd2e6ab7883510a555e07feaaae86c6d2fb2d7587ed47b84208e655f11776610"
PROJECT = "phasemoe-2-349acd6"
SUFFIX = os.environ.get("PHASEMOE_REPLICATION", "")
if SUFFIX:
    if not re.fullmatch(r"[a-z0-9-]{1,16}", SUFFIX):
        raise ValueError("Choose a 1-16 character lowercase replication suffix")
    PROJECT += "-" + SUFFIX
STAGES = {
    "prepare": 720,
    "l40s_kernel": 720,
    "l40s_serving": 2600,
    "h100_kernel": 1080,
    "h100_serving": 3200,
}
SUPPLEMENT = {"l40s_boundary": 1500, "h100_boundary": 1500}
PROBES = {"l40s_replicate": 360, "h100_replicate": 480}


def runtime():
    return (
        modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu24.04", add_python="3.12")
        .apt_install(
            "git", "libnuma1", "libgl1", "libglib2.0-0t64", "build-essential", "ninja-build", "curl"
        )
        .uv_pip_install(
            "torch==2.14.0+cu132",
            "torchaudio==2.11.1+cu132",
            "torchvision==0.29.2+cu132",
            "triton==3.8.0",
            "transformers==5.22.0",
            f"vllm @ https://wheels.vllm.ai/{PIN}/{WHEEL}#sha256={SHA}",
            extra_index_url="https://download.pytorch.org/whl/cu132",
            extra_options="--index-strategy unsafe-best-match",
        )
        .env(
            {
                "VLLM_NO_USAGE_STATS": "1",
                "DO_NOT_TRACK": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "OMP_NUM_THREADS": "4",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HUB_DOWNLOAD_TIMEOUT": "90",
                "CUDA_HOME": "/usr/local/cuda",
            }
        )
    )


def pack(dst):
    # Explicitly send tracked benchmark sources and the two prompt-state tensors only.
    repo = ROOT.parent
    dirs = {
        "implicit_grouping",
        "vllm_main_integration",
        "router_generated_schedule",
        "retest_vllm",
        "block_study",
        "investigation",
        "src",
        "approach_1_individual_kernel_fusion",
        "cross_hardware_validation",
        "production_baseline",
        "occupancy_specialized_down",
    }
    states = {
        f"vllm_main_integration/baseline/{s}/states.safetensors" for s in ["inputs", "external"]
    }
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo).decode().split("\0")
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for rel in tracked:
            if not rel or rel.split("/")[0] not in dirs:
                continue
            f = repo / rel
            if (
                rel in states
                or f.suffix in (".py", ".patch")
                or (
                    rel.startswith("cross_hardware_validation/")
                    and rel.split("/")[1] in ("configs", "workloads")
                    and f.suffix in (".json", ".jsonl", ".txt")
                )
            ):
                assert f.is_file() and not f.is_symlink()
                z.write(f, rel)
        assert states <= set(z.namelist())
        assert "cross_hardware_validation/environment/prepare.py" in z.namelist()


def worker(stage, seconds, weights, outputs, cache):
    # All imports for the serialized worker belong here. The subprocess uses the archived checkout.
    import os
    import signal
    import subprocess
    import sys
    import time
    import zipfile
    from pathlib import Path

    def run(deadline):
        start = time.time()
        if start >= deadline - 45:
            raise TimeoutError("Allocation window expired before setup")
        root = Path("/tmp/phase")
        with zipfile.ZipFile("/opt/phase.zip") as z:
            z.extractall(root)
        os.chdir(root)
        env = os.environ.copy()
        env.update(PYTHONPATH=str(root) + ":" + env.get("PYTHONPATH", ""), OMP_NUM_THREADS="4")
        module = "cross_hardware_validation."
        if stage == "prepare":
            args = [module + "environment.prepare"]
        else:
            assert Path("/weights/ready.json").is_file()
            device, phase = stage.split("_")
            basedir = Path("/out") / device
            dest = basedir / phase
            dest.mkdir(parents=True, exist_ok=True)
            cache_root = "/compile/" + device
            env.update(
                # CUDA stubs are for the JIT linker only. Keep native driver paths at runtime.
                LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:"
                + env.get("LIBRARY_PATH", ""),
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                XDG_CACHE_HOME=cache_root,
                VLLM_CACHE_ROOT=cache_root + "/vllm",
                TRITON_CACHE_DIR=cache_root + "/triton",
                TORCHINDUCTOR_CACHE_DIR=cache_root + "/inductor",
                FLASHINFER_WORKSPACE_BASE=cache_root + "/flashinfer",
                CUDA_CACHE_PATH=cache_root + "/cuda",
            )
            sku = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
            ).strip()
            if len(sku.splitlines()) != 1 or device.upper() not in sku.upper():
                raise RuntimeError("GPU mismatch: " + sku)
            print("Allocated", sku, flush=True)
            if stage == "h100_kernel":
                dump = Path("/tmp/phase-cute")
                dump.mkdir(exist_ok=True)
                env.update(CUTE_DSL_KEEP="ptx", CUTE_DSL_DUMP_DIR=str(dump))
            args = [
                module + "benchmarks." + ("kernel" if phase == "kernel" else "serving") + ".run",
                "--snapshot",
                "/weights/model",
                "--out",
                str(dest),
            ]
            if phase == "replicate":
                args[0] = module + "benchmarks.kernel.replicate"
                if not (basedir / "kernel/selection.json").exists():
                    raise RuntimeError("Need the original frozen choices")
            elif phase in ("serving", "boundary"):
                import shutil

                # Reuse one local copy between engine restarts in this single-use container.
                model = Path("/tmp/olmoe")
                shutil.copytree("/weights/model", model, ignore=shutil.ignore_patterns(".cache"))
                args[2] = str(model)
                args += [
                    "--selection",
                    str(basedir / "kernel/selection.json"),
                    "--seconds",
                    str(int(deadline - time.time() - 45)),
                ]
                if phase == "boundary":
                    args.append("--boundary")
            elif stage == "h100_kernel":
                args += ["--optional-seconds", "0"]
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", *args], env=env, start_new_session=True
        )
        rc = -1
        try:
            while proc.poll() is None:
                left = deadline - time.time() - 20
                if left <= 0:
                    raise TimeoutError("Wall deadline reached")
                try:
                    proc.wait(timeout=min(left, 30))
                except subprocess.TimeoutExpired:
                    outputs.commit()
            rc = proc.returncode
            repeat = stage.endswith("_replicate")
            counters = stage.endswith("_kernel") or stage == "l40s_boundary" or repeat
            probe_limit = 115 if repeat else 35
            if rc == 0 and counters and deadline - time.time() >= probe_limit + 25:
                # A missing NCU permission must never invalidate the paired measurements.
                probe = subprocess.Popen(
                    [sys.executable, "-u", "-m", module + "profiling.counters", *args[1:5]],
                    env=env,
                    start_new_session=True,
                )
                try:
                    print("Counter probe exit", probe.wait(timeout=probe_limit), flush=True)
                except subprocess.TimeoutExpired:
                    os.killpg(probe.pid, signal.SIGKILL)
                    probe.wait()
                    print("Counter probe timed out", flush=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            outputs.commit()
            if stage == "prepare":
                weights.commit()
            else:
                cache.commit()
        return {"exit": rc, "worker_time": time.time() - start}

    return run


def invoke(stage, seconds, archive, ledger):
    prepare = stage == "prepare"
    gpu = stage.split("_")[0]
    name = PROJECT + "-" + stage.replace("_", "-")
    app = modal.App(name, include_source=False, tags={"project": PROJECT, "stage": stage})
    weights, outputs, cache = [
        modal.Volume.from_name(PROJECT + "-" + k, create_if_missing=True)
        for k in ("weights", "outputs", "compile")
    ]
    volumes = {"/weights": weights if prepare else weights.read_only(), "/out": outputs}
    if not prepare:
        volumes["/compile"] = cache
    image = runtime().add_local_file(archive, "/opt/phase.zip")
    remote = app.function(
        image=image,
        volumes=volumes,
        serialized=True,
        name="measure",
        cpu=(2.0, 8.0),
        memory=(8192, 49152),
        max_containers=1,
        gpu=None if prepare else ("H100!" if gpu == "h100" else "L40S"),
        retries=0,
        timeout=seconds,
        startup_timeout=120,
        scaledown_window=2,
        single_use_containers=True,
    )(worker(stage, seconds, weights if prepare else None, outputs, None if prepare else cache))
    entry = ledger.reserve(stage, seconds)
    t = None
    try:
        with modal.enable_output(), app.run():
            t = time.time()
            call = remote.spawn(t + seconds)
            try:
                result = call.get(timeout=seconds + 50)
            except BaseException:
                call.cancel(terminate_containers=True)
                raise
            print("Worker", result, flush=True)
    except BaseException:
        ledger.close(entry, "failed", time.time() - t if t is not None else 0)
        raise
    ledger.close(entry, "complete" if result["exit"] == 0 else "failed", time.time() - t)
    if result["exit"]:
        raise RuntimeError(f"Remote stage {stage} failed with {result['exit']}")


def pull(scope=None):
    volume = modal.Volume.from_name(PROJECT + "-outputs")
    for f in volume.listdir("/", recursive=True):
        if f.type.name != "FILE":
            continue
        rel = Path(f.path.lstrip("/"))
        if scope and not rel.is_relative_to(scope):
            continue
        if rel.suffix in (".tmp", ".partial", ".part"):
            continue
        if (
            ".." in rel.parts
            or rel.is_absolute()
            or rel.suffix not in (".csv", ".json", ".gz", ".txt", ".md", ".jsonl", ".log")
        ):
            raise ValueError(f"Unexpected output {rel}")
        dest = ROOT / "results" / rel
        if dest.is_file() and dest.stat().st_size == f.size and dest.suffix == ".gz":
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        with tmp.open("wb") as h:
            volume.read_file_into_fileobj(f.path, h)
        assert tmp.stat().st_size == f.size
        os.replace(tmp, dest)


def main():
    if os.name == "nt":
        # Modal progress output contains characters outside the legacy console code page.
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=[*STAGES, *SUPPLEMENT, *PROBES, "all", "pull", "check"])
    p.add_argument("--seconds", type=int)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.stage == "pull":
        pull()
        return
    with tempfile.TemporaryDirectory() as d:
        archive = Path(d) / "code.zip"
        pack(archive)
        if args.stage == "check":
            print("Source bytes", archive.stat().st_size)
            runtime()
            return
        ledger = Ledger()
        marker = ledger.path.with_name("campaign.txt")
        if marker.exists():
            if marker.read_text().strip() != PROJECT:
                raise RuntimeError("Cannot resume with a different set of Modal volumes")
        elif SUFFIX:
            if ledger.entries:
                raise RuntimeError("Use an empty results directory for a separate replication")
            marker.write_text(PROJECT + "\n", encoding="utf8")
        for stage in STAGES if args.stage == "all" else [args.stage]:
            done = {r["stage"] for r in ledger.entries if r["status"] == "complete"}
            if stage in done:
                if args.resume:
                    continue
                raise RuntimeError("Already complete. Use --resume to skip.")
            if stage != "prepare" and "prepare" not in done:
                raise RuntimeError("Complete the CPU preparation stage first")
            if stage.startswith("h100") and "l40s_kernel" not in done:
                raise RuntimeError("Run L40S first")
            if stage.endswith("serving") and stage.replace("serving", "kernel") not in done:
                raise RuntimeError("No completed kernel selection")
            if stage.endswith("boundary") and stage.replace("boundary", "serving") not in done:
                raise RuntimeError("Complete the primary serving run before the supplement")
            if stage.endswith("replicate") and stage.replace("replicate", "kernel") not in done:
                raise RuntimeError("Finish the corresponding block study before profiling")
            invoke(stage, args.seconds or (STAGES | SUPPLEMENT | PROBES)[stage], archive, ledger)
            pull("environment" if stage == "prepare" else stage.replace("_", "/"))


if __name__ == "__main__":
    main()
