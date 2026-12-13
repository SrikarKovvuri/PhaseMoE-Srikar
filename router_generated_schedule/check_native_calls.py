"""Audit native router-to-expert calls, allocator requests, graph shapes and guarded GPU traces."""

import argparse
import gzip
import inspect
import json
from functools import partial
from pathlib import Path

import torch

from . import native
from .data import fingerprint, load_weights, load_x
from .measure import graph
from .schedule_oracle import check_grouped

# isort: split
# measure installs the shared block_study import path.
from profile_guarded import capture


def serving_config(snapshot):
    from vllm import EngineArgs

    args = EngineArgs(
        model=str(snapshot),
        skip_tokenizer_init=True,
        max_model_len=128,
        max_num_seqs=8,
        max_num_batched_tokens=128,
        dtype="bfloat16",
    )
    cfg = args.create_engine_config()
    c = cfg.compilation_config
    sizes = sorted(c.cudagraph_capture_sizes)
    return dict(
        max_num_seqs=cfg.scheduler_config.max_num_seqs,
        max_num_batched_tokens=cfg.scheduler_config.max_num_batched_tokens,
        performance_mode=str(cfg.performance_mode),
        cudagraph_mode=str(c.cudagraph_mode),
        sizes=sizes,
        rounded={str(t): next((s for s in sizes if s >= t), None) for t in (1, 2, 3, 4, 8)},
    )


def inputs(t, w1, w2, router, *, pad=False, kind="synthetic"):
    live_x = load_x(kind, t, 2)
    x = torch.cat([live_x, torch.zeros_like(live_x[:1])]) if pad else live_x
    cfg = native.get_config(len(x))

    def call(variant):
        p, ids = native.select(x, native.project(x, router))
        prep = native.prepare_assignment(ids, cfg) if variant == "prepared" else None
        return native.experts(x, w1, w2, p, ids, None, variant, prep)

    return x, call


def stat():
    values = torch.cuda.memory_stats()
    return {
        k: values[k]
        for k in (
            "allocation.all.allocated",
            "allocated_bytes.all.allocated",
            "requested_bytes.all.allocated",
            "allocated_bytes.all.current",
            "allocated_bytes.all.peak",
        )
    }


def allocations(fn):
    # The eager kernel census is collected separately. Keep the result alive across the read.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    a = stat()
    out = fn()
    torch.cuda.synchronize()
    b = stat()
    return out, dict(
        requests=b["allocation.all.allocated"] - a["allocation.all.allocated"],
        allocated_bytes=b["allocated_bytes.all.allocated"] - a["allocated_bytes.all.allocated"],
        requested_bytes=b["requested_bytes.all.allocated"] - a["requested_bytes.all.allocated"],
        peak_delta_bytes=b["allocated_bytes.all.peak"] - a["allocated_bytes.all.current"],
    )


def descriptor(ids, cfg, assignment):
    rows, owners, post = assignment
    n = post.item()
    if rows is None:
        assert torch.equal(owners, ids.flatten()) and n == ids.numel() * cfg["BLOCK_SIZE_M"]
        real = list(range(ids.numel()))
    else:
        check_grouped(
            ids.cpu().numpy(), rows.cpu().numpy(), owners.cpu().numpy(), n, cfg["BLOCK_SIZE_M"]
        )
        row_ids = rows[:n].tolist()
        real = [a for a in row_ids if a != ids.numel()]
    return dict(
        format="direct" if rows is None else "grouped",
        capacity=[None if arr is None else arr.numel() for arr in assignment],
        padded_rows=n,
        row_to_original=real,
        owners=owners[: n // cfg["BLOCK_SIZE_M"]].tolist(),
        owners_alias_routed_ids=owners.data_ptr() == ids.data_ptr(),
        ids_sha256=fingerprint(ids),
    )


def observe(x, w1, w2, wr, cfg):
    # Untimed pass-through hook. The timeline uses uninstrumented calls.
    op = native._runtime()[0]
    original = op._prepare_expert_assignment
    p, ids = native.select(x, native.project(x, wr))
    seen = {}
    for variant in ("untouched", "passthrough", "prepared"):
        records = []

        def intercept(*args, **kwargs):
            assignment = original(*args, **kwargs)
            records.append(assignment)
            return assignment

        op._prepare_expert_assignment = intercept
        try:
            assigned = native.prepare_assignment(ids, cfg) if variant == "prepared" else None
            native.experts(x, w1, w2, p, ids, None, variant, assigned)
        finally:
            op._prepare_expert_assignment = original
        assert len(records) == 1
        seen[variant] = descriptor(ids, cfg, records[0])
    return seen


def trace_summary(trace, *, expect_public=True):
    by_name = {}
    for item in trace["schedule"]:
        guards = [
            e
            for e in trace["events"]
            if e["name"].startswith("_profile_guard_") and e["grid"][0] == item["tag"]
        ]
        assert [e["name"] for e in guards] == ["_profile_guard_open", "_profile_guard_close"]
        start, end = guards
        acts = [e for e in trace["events"] if start["ts_us"] < e["ts_us"] < end["ts_us"]]
        assert acts and all(e["stream"] == start["stream"] for e in acts)
        seq = [(e["cat"], e["name"], e["grid"]) for e in acts]
        if expect_public:
            assert sum(name == "fused_moe_kernel" for _, name, _ in seq) == 2
        if item["method"] in by_name:
            assert by_name[item["method"]] == seq
        by_name[item["method"]] = seq
    return by_name


def invoked_configs(fn):
    from vllm.model_executor.layers.fused_moe.experts import triton_moe

    actual = triton_moe.invoke_fused_moe_triton_kernel
    signature = inspect.signature(actual)
    records = []

    def record(*args, **kw):
        bound = signature.bind(*args, **kw).arguments
        records.append(
            dict(
                config=dict(bound["config"]),
                top_k=bound["top_k"],
                input_shape=list(bound["A"].shape),
                output_shape=list(bound["C"].shape),
                input_weighted=bound["mul_routed_weight"],
                row_format="direct" if bound["sorted_token_ids"] is None else "grouped",
            )
        )
        return actual(*args, **kw)

    triton_moe.invoke_fused_moe_triton_kernel = record
    try:
        out = fn().clone()
    finally:
        triton_moe.invoke_fused_moe_triton_kernel = actual
    assert len(records) == 2
    return records, out


@torch.inference_mode()
def modular_run(args):
    from .data import fp32_oracle
    from .modular import ModelBlock

    w1, w2, wr = load_weights(args.snapshot)
    model = ModelBlock(w1, w2, wr, snapshot=args.snapshot)
    result = dict(
        platform=native.provenance(),
        backend=model.describe(),
        rows=[],
        input="captured independent-request decode X, group 2, real layer-zero weights",
    )
    for t in (1, 2, 3, 4, 8):
        x, legacy = inputs(t, w1, w2, wr, kind="decode")
        p, ids = native.select(x, native.project(x, wr))
        ref = fp32_oracle(x, w1, w2, p, ids)
        with model.context(t):
            fn = model.bind(x)
            default_configs, _ = invoked_configs(fn)
            changed_cfg = dict(native.get_config(t), BLOCK_SIZE_N=32)
            override_configs, override_out = invoked_configs(model.bind(x, changed_cfg))
            assert all(r["config"]["BLOCK_SIZE_N"] == 32 for r in override_configs)
            eager, ea = allocations(fn)
            g, replay_out = graph(fn)
            _, ga = allocations(g.replay)
            assert torch.equal(eager, replay_out)
            rel_l2 = float((eager.float() - ref).norm() / ref.norm())
            if rel_l2 > 0.01:
                raise AssertionError(f"Factory vs FP32 relative L2 {rel_l2}")
            override_rel_l2 = float((override_out.float() - ref).norm() / ref.norm())
            if override_rel_l2 > 0.01:
                raise AssertionError(
                    f"Factory config override vs FP32 relative L2 {override_rel_l2}"
                )
            trace = capture(
                {
                    "factory_eager": fn,
                    "factory_graph": g.replay,
                    "public_eager": lambda: legacy("untouched"),
                }
            )
        seq = trace_summary(trace, expect_public=False)
        result["rows"].append(
            dict(
                t=t,
                trace=trace,
                eager_alloc=ea,
                replay_alloc=ga,
                factory_graph_bitwise=True,
                public_bitwise=torch.equal(eager, legacy("untouched")),
                public_max_abs=float((eager.float() - legacy("untouched").float()).abs().max()),
                combined_vs_fp32_rel_l2=rel_l2,
                override_vs_fp32_rel_l2=override_rel_l2,
                config_override_bitwise=torch.equal(eager, override_out),
                observed_default=default_configs,
                observed_override=override_configs,
                activities={n: len(v) for n, v in seq.items()},
                eager_graph_sequence_equal=seq["factory_eager"] == seq["factory_graph"],
                factory_public_sequence_equal=seq["factory_eager"] == seq["public_eager"],
            )
        )
    return result


@torch.inference_mode()
def run(args):
    w1, w2, wr = load_weights(args.snapshot)
    result = dict(
        platform=native.provenance(),
        input="seeded synthetic X + real OLMoE layer-zero weights",
        serving_config=serving_config(args.snapshot),
        rows=[],
    )
    fns, live_refs = {}, {}
    for t, pad in [(1, False), (2, False), (3, False), (4, False), (8, False), (3, True)]:
        x, call = inputs(t, w1, w2, wr, pad=pad)
        cfg = native.get_config(len(x))
        shape = f"live{t}.exec{len(x)}"
        row = dict(
            shape=shape,
            live=t,
            executed=len(x),
            config=cfg,
            variants={},
            descriptor=observe(x, w1, w2, wr, cfg),
        )
        base = call("untouched")
        if pad:
            row["live_prefix_equal_to_exact3"] = torch.equal(base[:3], live_refs[3])
        else:
            live_refs[t] = base.clone()
        for variant in ("untouched", "passthrough", "prepared"):
            fn = partial(call, variant)
            fn()
            out, eager_allocation = allocations(fn)
            g, gout = graph(fn)
            gout.fill_(float("nan"))
            _, graph_allocation = allocations(g.replay)
            assert torch.equal(base, out) and torch.equal(base, gout)
            row["variants"][variant] = dict(
                eager_bitwise=True,
                graph_bitwise=True,
                eager_alloc=eager_allocation,
                graph_replay_alloc=graph_allocation,
                graph_output_shape=list(gout.shape),
                output_sha256=fingerprint(gout),
            )
            fns[shape + "/" + variant + "/eager"] = fn
            fns[shape + "/" + variant + "/graph"] = g.replay
        result["rows"].append(row)
    result["trace"] = capture(fns)
    seqs = trace_summary(result["trace"])
    for row in result["rows"]:
        base = row["shape"] + "/untouched/eager"
        for variant, info in row["variants"].items():
            for mode in ("eager", "graph"):
                key = f"{row['shape']}/{variant}/{mode}"
                info[mode + "_sequence_matches_untouched"] = seqs[base] == seqs[key]
                info[mode + "_activities"] = len(seqs[key])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--factory", action="store_true", help="Trace default model-factory dispatch versus public"
    )
    args = p.parse_args()
    data = modular_run(args) if args.factory else run(args)
    with gzip.open(args.output, "wt") as f:
        json.dump(data, f, separators=(",", ":"))
