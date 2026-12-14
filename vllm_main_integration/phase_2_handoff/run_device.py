"""Prepare or run a device-specific PhaseMoE layer replication from a pinned environment."""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True, choices=("l40", "rtx-a6000", "h100"))
    p.add_argument("--profile", type=Path, help="Override the selected device profile")
    p.add_argument("--tiles", type=Path, help="Override the shared native/candidate tile search")
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    profile = a.profile or HERE / "devices" / (a.device + ".json")
    cfg = json.loads(profile.read_text())
    tiles = (a.tiles or profile.parent / cfg["tiles"]).resolve()
    options = json.loads(tiles.read_text())
    if not options or len({json.dumps(c, sort_keys=True) for c in options}) != len(options):
        p.error("Provide a nonempty tile list without duplicates")
    out = a.output.resolve()
    args = ["--snapshot", str(a.snapshot.resolve()), "--out", str(out)]
    settings = ["--layers", *map(str, cfg["layers"]), "--rounds", str(cfg["rounds"])]
    module = "vllm_main_integration."
    cmds = [
        [sys.executable, "-m", module + "phase_2_handoff.stock", *args, *settings],
        [
            sys.executable,
            "-m",
            module + "benchmarks.smoke",
            "--snapshot",
            str(a.snapshot.resolve()),
        ],
    ]
    development = ROOT / "retest_vllm/inputs/states.safetensors"
    for phase in (
        "train",
        "select",
        "stress",
        "confirm",
        "external",
        "shapes",
        "overlap",
        "matrices",
    ):
        cmd = [sys.executable, "-m", module + "benchmarks.run", phase, *args, *settings]
        if phase in ("train", "select"):
            cmd.extend(["--inputs", str(development)])
        elif phase == "external":
            cmd.extend(
                [
                    "--inputs",
                    str(ROOT / "vllm_main_integration/baseline/external/states.safetensors"),
                ]
            )
        cmds.append(cmd)
    for phase in ("trace", "cache"):
        cmds.append(
            [
                sys.executable,
                "-m",
                module + "benchmarks.profile",
                phase,
                "--snapshot",
                str(a.snapshot.resolve()),
                "--inputs",
                str(development),
                "--out",
                str(out / "profiling"),
            ]
        )
    if a.dry_run:
        print(json.dumps(dict(profile=cfg, tiles=options, commands=cmds), indent=2))
        return
    import torch

    name = torch.cuda.get_device_name()
    match = (
        name == cfg["name_prefix"]
        if cfg["match"] == "exact"
        else (name == cfg["name_prefix"] or name.startswith(cfg["name_prefix"] + " "))
    )
    if not match or list(torch.cuda.get_device_capability()) != cfg["capability"]:
        p.error(f"Allocation returned {name}, {torch.cuda.get_device_capability()}")
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PHASEMOE_TILES_JSON=str(tiles))
    (out / "device-profile.json").write_text(
        json.dumps(
            dict(
                profile=cfg,
                tiles=options,
                name=name,
                torch=torch.__version__,
                cuda=torch.version.cuda,
                platform=platform.platform(),
                commands=cmds,
                slurm_job=os.getenv("SLURM_JOB_ID"),
            ),
            indent=2,
        )
    )
    subprocess.run(["nvidia-smi", "-q", "-f", str(out / "nvidia-smi.txt")], check=True)
    subprocess.run(cmds[0], cwd=ROOT, env=env, check=True)
    backend = json.loads((out / "auto-backend.json").read_text())
    if not backend["compute"].endswith("triton_moe.TritonExperts"):
        print(f"Saved stock results for {backend['compute']}. Triton controls are inapplicable.")
        return
    for cmd in cmds[1:]:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
