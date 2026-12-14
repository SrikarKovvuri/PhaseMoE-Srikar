"""Validate the pinned native factory, unchanged expert grids and live graph updates."""

import argparse
import json
from pathlib import Path

import torch

from retest_vllm.common import load_real, load_weights
from router_generated_schedule.measure import graph

from .factory import ModelBlock
from .variants import Arm, guarded_default


@torch.inference_mode()
def main(a):
    w = load_weights(a.snapshot)
    model = ModelBlock(*w, snapshot=a.snapshot)
    print(json.dumps(model.describe()), flush=True)
    for t in (2, 8):
        x = load_real("decode", t, 2)
        cfg = guarded_default(t)
        with model.context(t):
            stock = model.bind(x)().clone()
            for tag in ("A", "E", "B", "C", "D", "C_parallel", "D_parallel", "F", "G"):
                arm = Arm(model, x, tag, cfg)
                with arm.active() as fn:
                    g, out = graph(fn)
                    g.replay()
                    torch.cuda.synchronize()
                    print(
                        t,
                        tag,
                        cfg,
                        torch.equal(out, stock),
                        float((out - stock).abs().max()),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    main(p.parse_args())
