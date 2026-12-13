"""Repeat exactly the original fixed-tile overlap sweep with simultaneous GPU telemetry."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch

from retest_vllm import common
from router_generated_schedule import native
from router_generated_schedule.measure import runfile

from .owner import build_owner
from .run import HERE, diagnostic


@torch.inference_mode()
def main(a):
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Add /usr/lib/wsl/lib to PATH to record GPU telemetry")
    torch.set_float32_matmul_precision("highest")
    with runfile(a.out, "sensor-logged original T2 overlap screen") as d:
        freeze = json.loads(a.freeze.read_text())
        cfg = common.freeze("frozen")["2"]["native"]
        d.update(
            cfg=cfg,
            initial_freeze_sha256=hashlib.sha256(a.freeze.read_bytes()).hexdigest(),
            original_rule=freeze["overlap_sweep_rule"],
            native=native.provenance(),
        )
        owner = SimpleNamespace(owner=build_owner())
        w = common.load_weights(a.snapshot)
        d["repeat_training_rule"] = diagnostic(a, w, cfg, owner, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--screen", type=int, default=7)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--freeze", type=Path, default=HERE / "raw/frozen.json")
    main(p.parse_args())
