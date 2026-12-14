"""Measure the automatic backend before testing any Triton-specific intervention."""

import argparse
import json
from pathlib import Path

import torch

from retest_vllm.common import load_weights
from router_generated_schedule.measure import runfile
from vllm_main_integration.benchmarks.factory import ModelBlock
from vllm_main_integration.benchmarks.run import read_inputs
from vllm_main_integration.benchmarks.timing import Timed, paired


@torch.inference_mode()
def main(a):
    states = Path(__file__).resolve().parents[1] / "baseline/inputs/states.safetensors"
    with runfile(a.out / "automatic.json.gz", "cross-device stock factory") as raw:
        for layer in a.layers:
            model = ModelBlock(*load_weights(a.snapshot, layer), snapshot=a.snapshot)
            q = model.runner.routed_experts.quant_method
            kernel = q.moe_kernel
            compute = getattr(kernel, "fused_experts", kernel)
            impl = f"{type(compute).__module__}.{type(compute).__name__}"
            raw["backend"] = str(q.unquantized_backend)
            raw["compute"] = impl
            for t in (2, 8):
                with model.context(t):
                    for group in range(2, 7):
                        x = read_inputs(states, "decode", t, group, layer, 1 + (group - 2) % 4)
                        arm = Timed(model.bind(x))
                        eager = arm.fn().clone()
                        arm.graph.replay()
                        if not torch.equal(eager, arm.output):
                            raise RuntimeError("Stock eager and replay results differ")
                        timing = paired({"stock": arm}, 720 + group + layer + t, a.rounds)
                        raw["rows"].append(dict(layer=layer, group=group, t=t, timing=timing))
            del model
        (a.out / "auto-backend.json").write_text(
            json.dumps({"compute": raw["compute"], "backend": raw["backend"]}, indent=2)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--rounds", type=int, required=True)
    main(p.parse_args())
