"""Regenerate the CUPTI stage and kernel tables from the saved activity records."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify(events, tag):
    seq = []
    gemms = 0
    for e in events:
        sym = e["name"].lower()
        if "fused_moe_kernel" in sym:
            gemms += 1
            stage = f"FC{gemms}"
        elif "topkgating" in sym or "topk_gating" in sym:
            stage = "selection"
        elif any(
            s in sym
            for s in (
                "moe_align_block",
                "_align_64",
                "_separate",
                "fillfunctor",
                "sort_expert_tokens",
                "fused_gas_kernel",
                "direct_copy_kernel",
            )
        ):
            stage = "metadata"
        elif sym in ("_router", "_parallel_project"):
            stage = "projection+selection+metadata" if tag == "D" else "projection+selection"
        elif "act_and_mul" in sym or "silu" in sym:
            stage = "SwiGLU"
        elif "moe_sum" in sym:
            stage = "reduction"
        elif gemms == 0 and any(
            w in sym for w in ("gemm", "gemv", "cutlass", "matmul", "cublaslt::splitkreduce_kernel")
        ):
            stage = "projection"
        else:
            stage = "other"
        seq.append(stage)
    if gemms != 2:
        raise RuntimeError(f"Expected two Triton projections, got {gemms}")
    return seq


def resource_row(e):
    fields = e["args"]
    return {
        k: fields.get(k)
        for k in (
            "grid",
            "block",
            "registers per thread",
            "shared memory",
            "blocks per SM",
            "warps per SM",
            "est. achieved occupancy %",
            "stream",
        )
    }


def stage_tables(rows, out):
    kernels, stages, intervals, allocations = [], [], [], []
    for shape in rows:
        t = shape["t"]
        sampled = shape["samples"]
        bm = shape["tile"]["BLOCK_SIZE_M"]
        n = 8 * t
        direct = any(
            "FillFunctor" in event["name"]
            for event in next(s for s in sampled if s["method"] == "A/graph")["events"]
        )
        capacity = 0 if direct else n + 64 * (bm - 1)
        if n < 64:
            capacity = min(capacity, n * bm)
        # Two simultaneous BF16 work regions, each max(2048, 1024) wide per slot.
        allocations.append(
            dict(
                t=t,
                routed_workspace_bytes=2 * n * 2048 * 2,
                logits_bytes=2 * t * 64,
                native_topk_ids_probs_and_scratch_bytes=3 * 4 * n,
                native_schedule_extra_bytes=4 * (capacity + math.ceil(capacity / bm) + 1),
                native_sorted_capacity=capacity,
                fixture="stock layer 0, graph; logical source allocation sizes",
            )
        )
        for row in sampled:
            tag, mode = row["method"].split("/")
            names = classify(row["events"], tag)
            events = row["events"]
            first, last = events[0], events[-1]
            span = last["ts"] + last["dur"] - first["ts"]
            busy = sum(e["dur"] for e in events)
            intervals.append(
                dict(
                    t=t,
                    arm=tag,
                    mode=mode,
                    trial=row["trial"],
                    launches=len(events),
                    device_span_us=span,
                    kernel_sum_us=busy,
                    gap_us=span - busy,
                )
            )
            stage_us = defaultdict(float)
            counts_stage = Counter(names)
            for i, (stage, e) in enumerate(zip(names, row["events"])):
                stage_us[stage] += e["dur"]
                kernels.append(
                    dict(
                        t=t,
                        arm=tag,
                        mode=mode,
                        trial=row["trial"],
                        index=i,
                        stage=stage,
                        kernel=e["name"],
                        duration_us=e["dur"],
                        **resource_row(e),
                    )
                )
            for stage, duration in stage_us.items():
                stages.append(
                    dict(
                        t=t,
                        arm=tag,
                        mode=mode,
                        trial=row["trial"],
                        stage=stage,
                        duration_us=duration,
                        kernel_count=counts_stage[stage],
                    )
                )
    save_csv(out / "kernel_stages.csv", stages)
    save_csv(out / "kernel_launches.csv", kernels)
    save_csv(out / "intervals.csv", intervals)
    save_csv(out / "workspace.csv", allocations)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path(__file__).parent)
    args = p.parse_args()
    with gzip.open(args.dir / "trace.json.gz", "rt", encoding="utf-8") as f:
        stage_tables(json.load(f)["rows"], args.dir)
