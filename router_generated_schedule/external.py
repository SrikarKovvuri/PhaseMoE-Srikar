"""Eager/graph trials for historical vLLM or independently pinned SGLang on CUDA 12.8."""

import argparse
import hashlib
import importlib.metadata as md
import json
import sys
import tempfile
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from .data import CAPTURE, ROOT, fingerprint, fp32_oracle, load_weights, load_x

sys.path.insert(0, str(ROOT / "block_study"))
sys.path.insert(0, str(ROOT / "investigation"))
from common import errors  # noqa: E402
from method import paired, runfile  # noqa: E402


def sglang_call(w1, w2, router, snapshot):
    # Model loading ordinarily initializes the quantization registry before its linear layers.
    import sglang.srt.layers.quantization  # noqa: F401
    from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.models.olmoe import OlmoeMoE
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    args = ServerArgs(model_path=str(snapshot), device="cuda", dtype="bfloat16", tp_size=1)
    set_global_server_args_for_scheduler(args)
    initialize_moe_config(args)
    store = tempfile.TemporaryDirectory(prefix="phasemoe-sglang-rank-")
    init_distributed_environment(1, 0, Path(store.name, "rank_store").as_uri(), 0)
    initialize_model_parallel(1, 1)
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(w1.device):
            block = OlmoeMoE(64, 8, 2048, 1024, layer_id=0, prefix="model.layers.0.mlp")
    finally:
        torch.set_default_dtype(dtype)
    block.gate.weight.data = router
    block.experts.w13_weight.data = w1
    block.experts.w2_weight.data = w2
    for layer in (block.gate, block.experts):
        layer.quant_method.process_weights_after_loading(layer)
    block.eval()

    def sgl(x, diagnostics=False):
        if diagnostics:
            logits, _ = block.gate(x)
            top = block.topk(x, logits)
            return logits, top.topk_weights, top.topk_ids, block(x)
        return block(x)

    sgl.store = store
    sgl.backend = block.experts.quant_method.runner.runner_backend.value
    sgl.inplace = block.experts.moe_runner_config.inplace
    return sgl


def historical_call(w1, w2, router):
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, fused_topk

    def historical(x, diagnostics=False):
        logits = F.linear(x, router)
        p, ids = fused_topk(x, logits, 8, False)[:2]
        out = fused_experts(x, w1, w2, p, ids)
        return (logits, p, ids, out) if diagnostics else out

    return historical


def trace_one(fn, x):
    from torch.profiler import ProfilerActivity, profile

    inp = x.clone()
    fn(inp)
    inp.copy_(x)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn(inp)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "trace.json")
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    kernels = [
        dict(
            name=e["name"],
            duration_us=e["dur"],
            grid=e["args"].get("grid"),
            block=e["args"].get("block"),
            stream=e["args"].get("stream"),
        )
        for e in events
        if e.get("cat") == "kernel"
    ]
    if not kernels:
        raise RuntimeError("No CUDA kernels recorded by the external profiler")
    return kernels


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=["historical", "sglang"], required=True)
    parser.add_argument("--kinds", nargs="+", default=["decode", "prefill", "synthetic"])
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 2, 3, 4, 8])
    parser.add_argument("--groups", nargs="+", type=int, default=[2, 3, 4, 5, 6])
    parser.add_argument("--rounds", type=int, default=50)
    args = parser.parse_args()
    w1, w2, router = load_weights(args.snapshot)
    if args.backend == "sglang":
        run = {"sglang_0.5.6": sglang_call(w1, w2, router, args.snapshot)}
        packages = (
            "sglang",
            "sgl-kernel",
            "flashinfer-python",
            "flashinfer-cubin",
            "transformers",
            "torch",
        )
    else:
        run = {"vllm_0.11.2": historical_call(w1, w2, router)}
        packages = ("vllm", "flashinfer-python", "transformers", "torch")
    with runfile(args.output, "Historical and external routed blocks") as raw:
        raw.update(
            versions={k: md.version(k) for k in packages},
            reported_backends={
                name: dict(
                    backend=getattr(fn, "backend", "Triton"),
                    model_inplace=getattr(fn, "inplace", False),
                )
                for name, fn in run.items()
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
                    original = load_x(kind, t, group)
                    alternate = load_x(kind, t, group, alternate=True)
                    x = original.clone()
                    logits = F.linear(x, router)
                    ids0 = logits.float().argsort(dim=-1, descending=True, stable=True)[:, :8]
                    p0 = logits.float().softmax(-1).gather(-1, ids0)
                    oracle = fp32_oracle(x, w1, w2, p0, ids0)
                    row = dict(kind=kind, t=t, group=group, x_sha256=fingerprint(x), checks={})
                    functions, graphs = {}, []
                    for name, fn in run.items():
                        scores, p, ids, eager = fn(x, True)
                        eager = eager.clone()
                        x.copy_(original)
                        g = torch.cuda.CUDAGraph()
                        torch.cuda.synchronize()
                        with torch.cuda.graph(g):
                            out = fn(x)
                        x.copy_(original)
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
                        x.copy_(alternate)
                        alt_scores, alt_p, alt_ids, alt_y = fn(x, True)
                        alt_y = alt_y.clone()
                        alt_order = alt_scores.float().argsort(dim=-1, descending=True, stable=True)
                        alt_ids0 = alt_order[:, :8]
                        alt_p0 = alt_scores.float().softmax(-1).gather(-1, alt_ids0)
                        x.copy_(alternate)
                        g.replay()
                        check.update(
                            alternate_replay_bitwise=torch.equal(out, alt_y),
                            alternate_slots_exact=torch.equal(alt_ids, alt_ids0),
                            alternate_prob_close=torch.allclose(
                                alt_p, alt_p0, rtol=2e-5, atol=2e-6
                            ),
                            alternate_ref=errors(
                                out, fp32_oracle(alternate, w1, w2, alt_p0, alt_ids0)
                            ),
                        )
                        x.copy_(original)
                        functions[name + ".eager"] = lambda fn=fn: fn(x)
                        functions[name + ".graph"] = g.replay
                        graphs.append((g, out))
                    for _ in range(6):
                        for call in functions.values():
                            x.copy_(original)
                            call()
                    row.update(
                        paired(
                            functions,
                            4931 + k * 100 + t * 7 + group,
                            n=args.rounds,
                            warm=0,
                            before=lambda j: x.copy_(original),
                        )
                    )
                    raw["rows"].append(row)
                print(f"{kind} T={t} complete", flush=True)
        raw["kernel_samples_after_timing"] = {
            name: {
                str(t): trace_one(fn, load_x(args.kinds[0], t, args.groups[0])) for t in args.tokens
            }
            for name, fn in run.items()
        }
        summary = {}
        for kind in args.kinds:
            for t in args.tokens:
                rows = [r for r in raw["rows"] if (r["kind"], r["t"]) == (kind, t)]
                for name in run:
                    checks = [r["checks"][name] for r in rows]
                    entry = dict(
                        ordered_slots=all(
                            c["original_order_exact"] and c["alternate_slots_exact"] for c in checks
                        ),
                        graph_bitwise=all(
                            c["replay_bitwise"] and c["alternate_replay_bitwise"] for c in checks
                        ),
                        final_fp32=all(
                            c["final"]["passed"]
                            and c["graph_final"]["passed"]
                            and c["alternate_ref"]["passed"]
                            for c in checks
                        ),
                    )
                    for mode in ("eager", "graph"):
                        for clock in ("event", "wall"):
                            times = [
                                median(r["samples_us"][name + "." + mode][clock]) for r in rows
                            ]
                            entry[f"{mode}_{clock}_us"] = dict(
                                median=median(times), trial_range=[min(times), max(times)]
                            )
                    summary[f"{name}/{kind}/T{t}"] = entry
        raw["summary"] = summary
    if args.backend == "sglang":
        from sglang.srt.distributed import destroy_distributed_environment, destroy_model_parallel

        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
