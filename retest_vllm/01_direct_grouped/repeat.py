"""Confirm previously frozen complete T2 candidates using recorded laptop sensors."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from retest_vllm import common
from router_generated_schedule import native
from router_generated_schedule.measure import runfile

from .owner import build_owner
from .run import HERE, run_real


@torch.inference_mode()
def main(a):
    import shutil

    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Add /usr/lib/wsl/lib to PATH for power, clocks and temperature")
    torch.set_float32_matmul_precision("highest")
    if a.poison_output:
        import importlib

        checks = importlib.import_module("retest_vllm.02_selective_down.poison").run()
        with a.poison_output.open("x", encoding="utf-8") as f:
            json.dump(checks, f)
        print(len(checks), "poisoned selector checks passed", flush=True)
    frozen = json.loads(a.freeze.read_text())
    mask = sum(1 << int(k) for k, v in frozen["overlap_sweep_rule"].items() if v == "group")
    owner = SimpleNamespace(owner=build_owner(), adaptive=build_owner(True), rule_mask=mask)
    cfg = common.freeze("frozen")["2"]["native"]
    with runfile(a.out, "frozen two-token sensor-confirmed repetition") as d:
        d.update(
            native=native.provenance(),
            cfg=cfg,
            rounds=a.rounds,
            census=[],
            selected=frozen["selected"],
            tuned=frozen["configs"],
            frozen_constant=frozen["constant"],
            dev_overlap_rule=frozen["overlap_sweep_rule"],
            start_archive_sha256=hashlib.sha256(a.original.read_bytes()).hexdigest(),
            freeze_sha256=hashlib.sha256(a.freeze.read_bytes()).hexdigest(),
            sources={
                p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for p in HERE.glob("*.py")
            },
        )
        for layer in (0, 8, 15):
            w = common.load_weights(a.snapshot, layer)
            run_real(a, layer, w, cfg, owner, frozen["configs"], d)
            del w


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--poison-output", type=Path)
    p.add_argument("--freeze", type=Path, default=HERE / "raw/frozen.json")
    p.add_argument("--original", type=Path, default=HERE / "raw/results.json.gz")
    main(p.parse_args())
