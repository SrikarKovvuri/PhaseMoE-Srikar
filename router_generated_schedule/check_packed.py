"""Compare native grouped and word-indexed vLLM at every BF16 boundary on T=8."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .measure import errors
from .packed import SOURCE_SHA256, build_packed_invoke, packed_assignment
from .schedule_oracle import check_grouped, reference_words


def cases():
    rng = np.random.default_rng(2117)
    shared = np.array([63, 1, 2, 3, 4, 5, 6, 0], dtype=np.int32)
    return {
        "shared_8": np.tile(shared, (8, 1)),
        "disjoint_64": np.arange(64, dtype=np.int32).reshape(8, 8),
        "skewed": np.stack(
            [np.r_[shared[:4], rng.choice(np.arange(7, 62), 4, replace=False)] for _ in range(8)]
        ).astype(np.int32),
        "shuffled": np.stack([rng.choice(64, 8, replace=False) for _ in range(8)]).astype(np.int32),
    }


class Stages:
    def __init__(self, native, invoke, x, w1, w2, probs, assignment, cfg):
        self.native = native
        self.invoke = invoke
        self.x, self.w1, self.w2 = x, w1, w2
        self.probs, self.assignment, self.cfg = probs, assignment, cfg
        self.gate = x.new_empty((8, 8, 2048))
        self.act = x.new_empty((64, 1024))
        self.down = x.new_empty((8, 8, 2048))
        self.out = torch.empty_like(x)

    def tensors(self):
        return {
            "gate_up": self.gate,
            "swiglu": self.act,
            "weighted_down": self.down,
            "combined": self.out,
        }

    def run(self):
        common = dict(
            A_scale=None,
            B_scale=None,
            topk_weights=self.probs,
            sorted_token_ids=self.assignment[0],
            expert_ids=self.assignment[1],
            num_tokens_post_padded=self.assignment[2],
            config=self.cfg,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )
        self.invoke(self.x, self.w1, self.gate, top_k=8, mul_routed_weight=False, **common)
        self.native.apply_moe_activation(
            self.native.MoEActivation.SILU, self.act, self.gate.flatten(0, 1)
        )
        self.invoke(self.act, self.w2, self.down, top_k=1, mul_routed_weight=True, **common)
        self.native.ops.moe_sum(self.down, self.out)


def compare(stages, expected):
    result = {
        key: torch.equal(tensor, expected[key]) and bool(tensor.isfinite().all())
        for key, tensor in stages.tensors().items()
    }
    if not all(result.values()):
        raise AssertionError(f"Native vs packed mismatch at {result}")
    return result


def fp32_stages(native, ids):
    """Measure each mathematical prefix and each stage on its actual rounded input."""
    gate = torch.empty_like(native.gate, dtype=torch.float32)
    fully_float_down = torch.empty_like(native.down, dtype=torch.float32)
    rounded_input_down = torch.empty_like(fully_float_down)
    for expert in ids.unique().tolist():
        t, slot = torch.where(ids == expert)
        g = F.linear(native.x[t].float(), native.w1[expert].float())
        gate[t, slot] = g
        a, b = g.chunk(2, -1)
        w = native.w2[expert].float()
        p = native.probs[t, slot, None]
        fully_float_down[t, slot] = F.linear(F.silu(a) * b, w) * p
        rounded_input_down[t, slot] = F.linear(native.act[t * 8 + slot].float(), w) * p

    def swiglu(values):
        a, b = values.flatten(0, 1).chunk(2, -1)
        return F.silu(a) * b

    prefixes = dict(
        gate_up=gate,
        swiglu=swiglu(gate),
        weighted_down=fully_float_down,
        combined=fully_float_down.sum(1),
    )
    stage = dict(
        gate_up=gate,
        swiglu=swiglu(native.gate.float()),
        weighted_down=rounded_input_down,
        combined=native.down.float().sum(1),
    )
    return {
        label: {name: errors(native.tensors()[name], ref) for name, ref in mapping.items()}
        for label, mapping in (("fp32_from_x", prefixes), ("fp32_on_stage_input", stage))
    }


def run():
    import vllm

    native = importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")
    invoke = build_packed_invoke(native)
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(2107)
    torch.set_float32_matmul_precision("highest")

    def rand(shape, dtype=torch.bfloat16):
        return torch.randn(shape, device=device, dtype=dtype, generator=gen)

    x = rand((8, 2048))
    w1 = rand((64, 2048, 2048)).mul_(2048**-0.5)
    w2 = rand((64, 2048, 1024)).mul_(1024**-0.5)
    probs = torch.empty((8, 8), device=device)
    words = torch.empty((64,), dtype=torch.int32, device=device)
    compact = packed_assignment(words)
    assert all(
        p.untyped_storage().data_ptr() == words.untyped_storage().data_ptr() for p in compact
    )
    summary = dict(
        vllm=vllm.__version__,
        torch=torch.__version__,
        triton=triton.__version__,
        device=torch.cuda.get_device_name(),
        torch_seed=2107,
        route_seed=2117,
        native_source_sha256=SOURCE_SHA256,
        generated_source_sha256=invoke.packed_source_sha256,
        native_storage="official _prepare_expert_assignment",
        packed_bytes=256,
        checks=[],
    )
    for bm, gm in [(16, 1), (32, 4)]:
        cfg = dict(
            BLOCK_SIZE_M=bm,
            BLOCK_SIZE_N=64,
            BLOCK_SIZE_K=32,
            GROUP_SIZE_M=gm,
            num_warps=4,
            num_stages=3,
        )
        stages = Stages(native, invoke, x, w1, w2, probs, compact, cfg)
        graph = None
        for name, ids_np in cases().items():
            ids = torch.from_numpy(ids_np).to(device)
            x.copy_(rand(x.shape))
            probs.copy_(rand((8, 8), torch.float32).softmax(-1) * 0.8)
            words.fill_(-1)
            words.copy_(torch.from_numpy(reference_words(ids_np).view(np.int32)))
            assignment = native._prepare_expert_assignment(ids, cfg, 8, 8, 64, None)
            check_grouped(ids_np, *(a.cpu().numpy() for a in assignment), bm)
            baseline = Stages(
                native, native.invoke_fused_moe_triton_kernel, x, w1, w2, probs, assignment, cfg
            )
            for tensor in baseline.tensors().values():
                tensor.fill_(float("nan"))
            baseline.run()
            expected = baseline.tensors()
            references = fp32_stages(baseline, ids)
            full = references["fp32_from_x"]["combined"]
            for tensor in stages.tensors().values():
                tensor.fill_(float("nan"))
            stages.run()
            eager = compare(stages, expected)
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    stages.run()
            for tensor in stages.tensors().values():
                tensor.fill_(float("nan"))
            graph.replay()
            replay = compare(stages, expected)
            summary["checks"].append(
                dict(
                    case=name,
                    config=cfg,
                    active_experts=len(np.unique(ids_np)),
                    eager_bitwise=eager,
                    graph_bitwise=replay,
                    combined_vs_fp32_rel_l2=full["relative_l2"],
                    combined_vs_fp32_max_abs=full["max_abs"],
                    stage_errors=references,
                )
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    result = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(result)
    else:
        print(result)
    failures = [
        (r["case"], label, stage)
        for r in report["checks"]
        for label, checks in r["stage_errors"].items()
        for stage, error in checks.items()
        if not error["passed"]
    ]
    if failures:
        raise SystemExit(f"FP32 stage tolerance failures: {failures}")
