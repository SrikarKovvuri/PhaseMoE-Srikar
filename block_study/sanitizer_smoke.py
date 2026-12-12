"""Short full-shape memory-check target for the frozen kernels."""

import torch
from baselines import cfg_for
from block_runtime import ROOT, inputs, route_for, weights
from comparison import plans
from method import graph, load
from phasemoe.triton_backend import moe_triton


@torch.inference_mode()
def main():
    tuned = load(ROOT / "block_study/raw/tune.json.gz")
    dt = load(ROOT / "direct_indexed/frozen.json")
    w = weights()
    for t in (1, 3, 32, 96):
        x = inputs(t, t)
        r = route_for(t, "random", t).to("cuda")
        methods = plans(x, w, r, cfg_for(tuned, t), dt, t <= 32)
        graphs = {name: graph(block.run) for name, block in methods.items()}
        for kind in ("max", "min"):
            fresh = route_for(t, kind, t + 7).to("cuda")
            r.expert_ids.copy_(fresh.expert_ids)
            r.weights.copy_(fresh.weights)
            expected = moe_triton(x, w, r, strategy="grouped")
            for name, replay in graphs.items():
                replay()
                if not torch.equal(methods[name].out, expected):
                    raise AssertionError((t, kind, name))
        print("passed", t, list(methods), flush=True)


if __name__ == "__main__":
    main()
