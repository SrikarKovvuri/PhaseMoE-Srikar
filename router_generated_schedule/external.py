"""Paired historical vLLM and external SGLang routed-block controls (CUDA 12.8)."""

import argparse
import hashlib
import importlib.metadata as md
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import CAPTURE, ROOT, fingerprint, fp32_oracle, load_weights, load_x

sys.path.insert(0, str(ROOT / "block_study"))
sys.path.insert(0, str(ROOT / "investigation"))
from common import errors  # noqa: E402
from method import paired, runfile  # noqa: E402


def backends(w1, w2, router):
    from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts as sgl_experts
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.topk import fused_topk as sgl_topk
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, fused_topk

    set_global_server_args_for_scheduler(ServerArgs(model_path="unused", device="cuda"))
    scfg = MoeRunnerConfig(num_experts=64, num_local_experts=64, top_k=8, inplace=False)

    def sgl(x, diagnostics=False):
        logits = F.linear(x, router)
        p, ids = sgl_topk(x, logits, 8, False)[:2]
        out = sgl_experts(x, w1, w2, StandardTopKOutput(p, ids, logits), scfg)
        return (logits, p, ids, out) if diagnostics else out

    def historical(x, diagnostics=False):
        logits = F.linear(x, router)
        p, ids = fused_topk(x, logits, 8, False)[:2]
        out = fused_experts(x, w1, w2, p, ids)
        return (logits, p, ids, out) if diagnostics else out

    return {"sglang_0.5.6": sgl, "vllm_0.11.2": historical}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--kinds", nargs="+", default=["decode", "prefill", "synthetic"])
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 2, 3, 4, 8])
    parser.add_argument("--groups", nargs="+", type=int, default=[2, 3, 4, 5, 6])
    parser.add_argument("--rounds", type=int, default=50)
    args = parser.parse_args()
    w1, w2, router = load_weights(args.snapshot)
    run = backends(w1, w2, router)
    with runfile(args.output, "Historical and external routed blocks") as raw:
        raw.update(
            versions={
                k: md.version(k) for k in ("vllm", "sglang", "sgl-kernel", "flashinfer-python")
            },
            reported_backends={
                "sglang_0.5.6": "sglang.fused_moe_triton.fused_experts",
                "vllm_0.11.2": "vllm.fused_moe.fused_experts (historical)",
            },
            config="Shipped default for each operator; no external configuration override",
            contract="BF16 linear, full softmax top-8 without renormalization, public BF16 experts",
            capture_sha256=hashlib.sha256(CAPTURE.read_bytes()).hexdigest(),
            driver_sha256=hashlib.sha256(
                Path(__file__).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
            seed=4931,
            rounds=args.rounds,
            graph="isolated exact shape",
            rows=[],
        )
        for k, kind in enumerate(args.kinds):
            for t in args.tokens:
                for group in args.groups:
                    x = load_x(kind, t, group)
                    logits = F.linear(x, router)
                    ids0 = logits.float().argsort(dim=-1, descending=True, stable=True)[:, :8]
                    p0 = logits.float().softmax(-1).gather(-1, ids0)
                    oracle = fp32_oracle(x, w1, w2, p0, ids0)
                    row = dict(kind=kind, t=t, group=group, x_sha256=fingerprint(x), checks={})
                    functions, graphs = {}, []
                    for name, fn in run.items():
                        scores, p, ids, eager = fn(x, True)
                        g = torch.cuda.CUDAGraph()
                        torch.cuda.synchronize()
                        with torch.cuda.graph(g):
                            out = fn(x)
                        g.replay()
                        check = dict(
                            router_logits_exact=bool(torch.equal(scores, logits)),
                            original_order_exact=bool(torch.equal(ids, ids0)),
                            ids=ids.cpu().tolist(),
                            p_sha256=fingerprint(p),
                            probabilities_max_abs=(p - p0).abs().max().item(),
                            probabilities_close=torch.allclose(p, p0, rtol=2e-5, atol=2e-6),
                            final=errors(eager, oracle),
                            graph_final=errors(out, oracle),
                            replay_bitwise=torch.equal(out, eager),
                        )
                        row["checks"][name] = check
                        functions[name + ".eager"] = lambda fn=fn: fn(x)
                        functions[name + ".graph"] = g.replay
                        graphs.append((g, out))
                    row.update(
                        paired(functions, 4931 + k * 100 + t * 7 + group, n=args.rounds, warm=6)
                    )
                    raw["rows"].append(row)
                print(f"{kind} T={t} complete", flush=True)


if __name__ == "__main__":
    main()
