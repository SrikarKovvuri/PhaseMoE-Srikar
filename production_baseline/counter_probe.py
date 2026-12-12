"""A single full B1 call inside the Nsight Compute capture range."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "block_study"))
import torch
from baselines import cfg_for
from block_runtime import ROOT, Block, inputs, route_for, weights
from method import load


@torch.inference_mode()
def main():
    t = 8
    cfg = cfg_for(load(ROOT / "block_study/raw/tune.json.gz"), t)
    plan = Block(inputs(t, 0), weights(), route_for(t, "random", 0).to("cuda"), cfg)
    plan.run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    plan.run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
