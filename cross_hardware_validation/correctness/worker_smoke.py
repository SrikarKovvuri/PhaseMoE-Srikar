"""Local pinned-runtime smoke of the exact worker rewrites, including CUDA graph padding."""

import argparse
import json
import tempfile
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from cross_hardware_validation.integrations.diagnostic import Trace
from cross_hardware_validation.integrations.runtime import MoERunner, Runtime, experts
from implicit_grouping.benchmarks.arms import catalog, synthetic_model
from implicit_grouping.benchmarks.run import generated, realizer
from router_generated_schedule.measure import graph


@torch.inference_mode()
def run(out):
    model = synthetic_model(64)
    basis = realizer(model.weights[2])
    cfg = catalog(64, 2)[2]
    originals = {}
    evidence = dict(
        device=torch.cuda.get_device_name(),
        vllm=version("vllm"),
        fixture="one synthetic BF16 OLMoE block",
        strategies={},
    )
    for action in ("stock", "A", "B", "C", "D", "E"):
        runtime = Runtime(dict(action=action, variant=action, tile=cfg, output=out), True, "cuda")
        trace = runtime.trace = Trace(runtime, 1, 16)
        with ExitStack() as stack:
            for cls, method in [
                (MoERunner, "_forward_impl"),
                (MoERunner, "_apply_quant_method"),
                (experts.TritonExperts, "apply"),
                (GPUModelRunner, "execute_model"),
            ]:
                stack.enter_context(patch.object(cls, method, getattr(cls, method)))
            runtime.apply()
            trace.mark(action)
            checks = []
            for t in (1, 2, 4):
                states, expected = generated(64, t, "identical", 891, basis)
                x = states[0].clone()
                mask = torch.ones(t, device="cuda", dtype=torch.bool)
                with (
                    set_current_vllm_config(model.cfg),
                    set_forward_context(None, model.cfg, num_tokens=t, is_padding=mask),
                ):
                    g, y = graph(model.bind(x))
                    for i, live in [(0, t), (1, 1), (1, t)]:
                        x.copy_(states[i])
                        mask.copy_(torch.arange(t, device="cuda") >= live)
                        y.fill_(float("nan"))
                        trace.begin_step(False)
                        g.replay()
                        batch = SimpleNamespace(
                            num_tokens=live,
                            num_tokens_after_padding=t,
                            is_prefilling_np=np.zeros(live, bool),
                            num_reqs=live,
                        )
                        trace.end_step(False, batch, SimpleNamespace(cg_mode="graph"))
                        assert trace.samples[-1]["ids"] == expected[i][:live]
                        if live < t:
                            assert (trace.ids[0, live:t] == -1).all()
                        key = t, i, live
                        if action == "stock":
                            originals[key] = y[:live].clone()
                        torch.testing.assert_close(y[:live], originals[key], atol=0.02, rtol=0.03)
                        err = (y[:live].float() - originals[key].float()).abs()
                        rel = err.norm() / originals[key].float().norm().clamp_min(1e-8)
                        assert rel <= 0.01
                        checks.append(
                            dict(
                                t=t,
                                live=live,
                                state=i,
                                exact_ids=True,
                                finite=bool(y[:live].isfinite().all()),
                                max_abs=err.max().item(),
                                relative_l2=rel.item(),
                                bitwise=torch.equal(y[:live], originals[key]),
                            )
                        )
                        if t != 2:
                            assert torch.equal(y[:live], originals[key])
            result = json.loads(Path(trace.mark(None)).read_text())
            print(action, result["paths"], result["activated"], runtime.status(), flush=True)
            assert result["eligible"] == 3
            assert result["activated"] == (3 if action in "BCDE" else 0)
            assert runtime.capture_layers == (set() if action == "stock" else {0})
            evidence["strategies"][action] = dict(
                status=runtime.status(),
                paths=result["paths"],
                activated=result["activated"],
                checks=checks,
            )
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    output = parser.parse_args().out
    with tempfile.TemporaryDirectory(prefix="phase-smoke-") as d:
        evidence = run(d)
        if output:
            with output.open("x") as f:
                json.dump(evidence, f, indent=2)
                f.write("\n")
