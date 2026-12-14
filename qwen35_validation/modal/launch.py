"""One time-limited remote allocation per stage. Local CLI, no Modal deployment."""

import argparse
import os
import re
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import modal

from cross_hardware_validation.modal.launch import PROJECT, pack, runtime

from .budget import BASE, SERVING, Campaign

NAME = "phasemoe-3-qwen-2508b24"
SUFFIX = os.getenv("PHASEMOE_REPLICATION", "")
if SUFFIX:
    if not re.fullmatch(r"[a-z0-9-]{1,16}", SUFFIX):
        raise ValueError(SUFFIX)
    NAME += "-" + SUFFIX


def archive(dst):
    pack(dst)
    files = (
        subprocess.check_output(["git", "ls-files", "-z", "qwen35_validation"], cwd=BASE.parent)
        .decode()
        .split("\0")
    )
    with zipfile.ZipFile(dst, "a", compression=zipfile.ZIP_DEFLATED) as z:
        for name in files:
            if name.endswith(".py") or name == "qwen35_validation/environment/checkpoint.json":
                path = BASE.parent / name
                assert path.is_file() and not path.is_symlink()
                z.write(path, name)
        assert "qwen35_validation/environment/checkpoint.json" in z.namelist()


def worker(stage, outputs, weights, states, cache, extra, local):
    import os
    import shutil
    import signal
    import subprocess
    import sys
    import time
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    def run(deadline):
        root = Path("/tmp/phase")
        with zipfile.ZipFile("/opt/phase.zip") as z:
            z.extractall(root)
        os.chdir(root)
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(root) + ":" + env.get("PYTHONPATH", ""),
            PHASE_DEADLINE=str(int(deadline - 40)),
        )
        if stage in ("prepare", "prompts"):
            commands = [["workloads.prepare"]]
            if stage == "prepare":
                commands.insert(0, ["environment.prepare"])
        else:
            assert Path("/weights/ready.json").exists()
            assert Path("/weights/prompts/inputs.json").exists()
            gpu = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,uuid,memory.free", "--format=csv,noheader"],
                text=True,
            ).strip()
            print("Allocated", gpu, flush=True)
            assert "H100" in gpu and len(gpu.splitlines()) == 1
            cache_root = "/compile/h100"
            env.update(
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
            model = Path("/weights/model")
            if local:
                env["QWEN_LOAD_THREADS"] = "4"
                temp = Path("/tmp/qwen-model")
                print("Staging", shutil.disk_usage(temp.parent), flush=True)
                temp.mkdir()
                files = [p for p in model.iterdir() if p.is_file()]
                with ThreadPoolExecutor(6) as pool:
                    list(pool.map(lambda p: shutil.copyfile(p, temp / p.name), files))
                model = temp
                print("Staged", len(files), "files", int(deadline - time.time()), flush=True)
            common = ["--model", str(model)]
            if stage in ("followup", "validation"):
                # Frozen choices only. Reuse this new allocation for three serial
                # processes so the GPU is never held during a client-side download.
                if not Path("/out/block/selection.json").is_file():
                    raise RuntimeError("Missing frozen development choices")
                block = [*common, "--out", "/out/block", "--states", "/states"]
                commands = [
                    [
                        "integrations.capture",
                        *common,
                        "--out",
                        "/out/capture",
                        "--states",
                        "/states",
                        "--split",
                        "unseen",
                    ],
                    ["benchmarks.kernel.run", *block, "--split", "unseen"],
                    ["diagnostics", *block],
                ]
                if stage == "validation":
                    commands.append(
                        [
                            "benchmarks.serving.run",
                            *common,
                            "--stage",
                            "replicate",
                            "--selection",
                            "/out/block/selection.json",
                            "--out",
                            "/out/serving",
                            "--secondary",
                            "yes",
                            "--diagnostics",
                            "no",
                        ]
                    )
            elif stage in ("capture", "unseen"):
                commands = [
                    [
                        "integrations.capture",
                        *common,
                        "--out",
                        "/out/capture",
                        "--states",
                        "/states",
                    ]
                ]
                if stage == "unseen":
                    commands[0].extend(["--split", "unseen"])
            elif stage in ("block", "controls", "repeat"):
                module = "diagnostics" if stage == "controls" else "benchmarks.kernel.run"
                commands = [[module, *common, "--out", "/out/block", "--states", "/states"]]
                if stage == "repeat":
                    commands[0].extend(["--split", "unseen"])
            else:
                commands = [
                    [
                        "benchmarks.serving.run",
                        *common,
                        "--stage",
                        stage,
                        "--selection",
                        "/out/block/selection.json",
                        "--out",
                        "/out/serving",
                    ]
                ]
            commands[0].extend(extra)
        try:
            for mod, *args in commands:
                if stage == "validation" and mod == "benchmarks.serving.run":
                    if deadline - time.time() < 565:
                        print("Reserved window too short for four new engines", flush=True)
                        return 2
                if time.time() >= deadline - 45:
                    raise TimeoutError("No setup window left")
                print("Starting", mod, *args, flush=True)
                proc = subprocess.Popen(
                    [sys.executable, "-u", "-m", "qwen35_validation." + mod, *args],
                    env=env,
                    start_new_session=True,
                )
                try:
                    while proc.poll() is None:
                        left = deadline - time.time() - 20
                        if left <= 0:
                            raise TimeoutError("Wall deadline")
                        try:
                            proc.wait(timeout=min(35, left))
                        except subprocess.TimeoutExpired:
                            outputs.commit()
                    if proc.returncode:
                        return proc.returncode
                    if stage in ("followup", "validation"):
                        outputs.commit()
                        if mod == "integrations.capture":
                            states.commit()
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            return 0
        finally:
            outputs.commit()
            if weights is not None:
                weights.commit()
            if states is not None:
                states.commit()
            if cache is not None:
                cache.commit()

    return run


def launch(opts, extra, src):
    stage = opts.stage
    cpu = stage in ("prepare", "prompts")
    app = modal.App(NAME + "-" + stage, include_source=False)
    weights, outputs, states = [
        modal.Volume.from_name(NAME + "-" + k, create_if_missing=True)
        for k in ("weights", "outputs", "states")
    ]
    volumes = {"/weights": weights if cpu else weights.read_only(), "/out": outputs}
    cache = None
    if not cpu:
        cache = modal.Volume.from_name(PROJECT + "-compile", create_if_missing=True)
        volumes.update({"/compile": cache, "/states": states})
    remote = app.function(
        image=runtime().add_local_file(src, "/opt/phase.zip"),
        volumes=volumes,
        serialized=True,
        name="measure",
        cpu=(2.0, 8.0),
        memory=(8192, 49152),
        max_containers=1,
        gpu=None if cpu else "H100!",
        retries=0,
        timeout=opts.seconds,
        startup_timeout=120,
        scaledown_window=2,
        single_use_containers=True,
    )(
        worker(
            stage,
            outputs,
            weights if cpu else None,
            None if cpu else states,
            cache,
            extra,
            opts.local,
        )
    )
    ledger = Campaign()
    ledger.reserve(stage, opts.seconds)
    t = time.time()
    rc = -1
    with modal.enable_output(), app.run():
        call = remote.spawn(t + opts.seconds)
        try:
            rc = call.get(timeout=opts.seconds + 30)
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
    ledger.close("complete" if rc == 0 else "failed", time.time() - t)
    if rc:
        raise RuntimeError(f"{stage} exited {rc}")


def pull(scope):
    volume = modal.Volume.from_name(NAME + "-outputs")
    for file in volume.listdir("/", recursive=True):
        rel = Path(file.path.lstrip("/"))
        if file.type.name != "FILE" or (scope and not rel.is_relative_to(scope)):
            continue
        if rel.suffix in (".tmp", ".partial", ".part"):
            continue
        if (
            ".." in rel.parts
            or rel.is_absolute()
            or rel.suffix not in (".csv", ".json", ".gz", ".txt", ".md", ".jsonl", ".log")
            or file.size > 90_000_000
        ):
            raise ValueError(str(rel))
        dest = BASE / "results" / rel
        if dest.exists() and dest.suffix == ".gz" and dest.stat().st_size == file.size:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        with tmp.open("wb") as f:
            volume.read_file_into_fileobj(file.path, f)
        assert tmp.stat().st_size == file.size
        os.replace(tmp, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=sorted(
            SERVING
            | {
                "check",
                "prepare",
                "prompts",
                "capture",
                "unseen",
                "block",
                "controls",
                "repeat",
                "followup",
                "validation",
                "pull",
            }
        ),
    )
    p.add_argument("--seconds", type=int)
    p.add_argument("--scope", default="")
    p.add_argument("--local", action="store_true", help="Stage weights on local scratch")
    a, extra = p.parse_known_args()
    if a.stage == "pull":
        return pull(a.scope)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "code.zip"
        archive(src)
        if a.stage == "check":
            print("Archive bytes", src.stat().st_size)
            runtime()
            return
        if not a.seconds:
            p.error("Set --seconds for paid stages")
        launch(a, extra, src)
    if a.stage == "prepare":
        pull("environment")
        pull("workloads")
    elif a.stage in ("followup", "validation"):
        pull("capture")
        pull("block")
        if a.stage == "validation":
            pull("serving/replicate")
    elif a.stage in ("capture", "unseen"):
        pull("capture")
    elif a.stage in SERVING:
        pull("serving")
    else:
        pull("workloads" if a.stage == "prompts" else "block")


if __name__ == "__main__":
    main()
