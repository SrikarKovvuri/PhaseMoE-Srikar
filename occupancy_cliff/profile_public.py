"""Guarded CUPTI timeline of real public vLLM graphs at the 16-to-17 boundary."""

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from occupancy_cliff.production import (
    format_weights,
    load_published,
    prepare,
    public_call,
    public_parity,
)
from occupancy_cliff.run import ROOT, Case, casekey, checked, prior_device_table, provenance

# isort: split
# run imports the shared benchmark bootstrap before these historical modules.
from block_runtime import weights
from method import load, runfile
from profile_guarded import capture


def alignment(case, stage):
    stage.run()
    bm = stage.bm
    padded = int(stage.padded.item())
    tiles = stage.experts[: padded // bm].long().cpu()
    order = stage.sorted_ids[:padded].long().cpu()
    assignments = case.r.expert_ids.numel()
    valid = (order >= 0) & (order < assignments)
    expected = [(n + bm - 1) // bm for n in case.counts]
    actual = torch.bincount(tiles, minlength=64).tolist()
    if padded != sum(expected) * bm or actual != expected:
        raise ValueError("Native alignment differs from routing histogram")
    if not torch.equal(order[valid].sort().values, torch.arange(assignments)):
        raise ValueError("Native alignment lost or repeated an assignment")
    if not torch.equal(
        tiles.repeat_interleave(bm)[valid], case.r.expert_ids.cpu().view(-1)[order[valid]]
    ):
        raise ValueError("Native tile associates assignment with the wrong expert")
    return dict(
        device_padded_rows=padded,
        productive_row_tiles=len(tiles),
        productive_tiles_per_expert=actual,
        padding_rows=padded - assignments,
        sorted_id_capacity=stage.sorted_ids.numel(),
        assignment_order_and_experts_verified=True,
    )


def classify(event, projections_seen):
    name = event["name"]
    if name == "fused_moe_kernel":
        return ("gate_up", "down")[projections_seen] if projections_seen < 2 else "extra_projection"
    if "align_block_size" in name or "count_and_sort_expert_tokens" in name:
        return "alignment"
    if "act_and_mul_kernel" in name:
        return "swiglu"
    if "reduce_kernel" in name or "moe_sum_kernel" in name:
        return "combine"
    if "copy_kernel" in name or "direct_copy" in name:
        return "id_cast"
    return "other"


def parse_intervals(trace):
    events = trace["events"]
    intervals = []
    for item in trace["schedule"]:
        tag = item["tag"]
        markers = [
            e for e in events if e["name"].startswith("_profile_guard_") and e["grid"][0] == tag
        ]
        if [e["name"] for e in markers] != ["_profile_guard_open", "_profile_guard_close"]:
            raise ValueError(f"Missing or reordered guard pair {tag}")
        opened, closed = markers
        start = opened["ts_us"] + opened["dur_us"]
        end = closed["ts_us"]
        inside = [e for e in events if opened["ts_us"] < e["ts_us"] < end]
        if not inside or any(
            e["stream"] != opened["stream"]
            or e["ts_us"] < start - 0.1
            or e["ts_us"] + e["dur_us"] > end + 0.1
            or e["name"].startswith("_profile_guard_")
            for e in inside
        ):
            raise ValueError(f"Invalid device interval {tag}")
        stages = []
        totals = Counter()
        gemms = 0
        for e in inside:
            role = classify(e, gemms)
            gemms += int(e["name"] == "fused_moe_kernel")
            stages.append({"role": role, **e})
            totals[role] += e["dur_us"]
        sequence = [s["role"] for s in stages]
        if gemms != 2 or any(
            sequence.count(kind) != 1
            for kind in ("id_cast", "gate_up", "swiglu", "down", "combine")
        ):
            raise ValueError((tag, sequence))
        if "alignment" not in sequence or any(
            sequence.index(a) >= sequence.index(b)
            for a, b in zip(
                ("id_cast", "alignment", "gate_up", "swiglu", "down"),
                ("alignment", "gate_up", "swiglu", "down", "combine"),
            )
        ):
            raise ValueError((tag, sequence))
        span = inside[-1]["ts_us"] + inside[-1]["dur_us"] - inside[0]["ts_us"]
        intervals.append(
            {
                **item,
                "activities": stages,
                "stage_us": dict(totals),
                "gpu_span_us": span,
                "gpu_activity_us": sum(totals.values()),
            }
        )
    return intervals


@torch.inference_mode()
def record(args):
    frozen = load(args.frozen)
    with runfile(args.output, "guarded public vLLM occupancy timeline") as data:
        provenance(data)
        data["frozen_sha256"] = hashlib.sha256(args.frozen.read_bytes()).hexdigest()
        data["input_seed"] = args.seed
        data["protocol"] = (
            "Four independently guarded warmed CUDA Graph replays per arm, shuffled within rounds"
        )
        data["public_wheel_source"] = "vllm==0.11.2"
        w = weights()
        pw = format_weights(w)
        module = load_published(args.wheel)
        archived = prior_device_table()
        graphs, outputs, cases = {}, {}, {}
        retained_inputs = []
        for rows in (16, 17):
            case = Case(32, str(rows), args.seed, w, pw, module, True)
            retained_inputs.append(case)
            t = case.x.shape[0]
            key = min(archived, key=lambda n: abs(n - t))
            configs = {
                "archived": archived[key],
                "frozen": frozen["choices"][casekey(32, str(rows))]["public/block"],
            }
            for source, cfg in configs.items():
                name = f"{source}_{rows}"
                staged = prepare(module, case.x, pw, case.r, cfg)
                metadata = alignment(case, staged)
                invoke = public_call(case.x, pw, case.r, cfg)
                public_ref = invoke().clone()
                graph = torch.cuda.CUDAGraph()
                torch.cuda.synchronize()
                with torch.cuda.graph(graph):
                    out = invoke()
                graph.replay()
                if not torch.equal(public_ref, out):
                    raise ValueError("Graph and eager public outputs disagree")
                graphs[name], outputs[name] = graph, (out, public_ref)
                cases[name] = {
                    **case.meta,
                    "rows_per_expert": rows,
                    "config": cfg,
                    "alignment": metadata,
                    "public_parity": public_parity(module, case.x, pw, case.r, cfg),
                    "phase_reference": checked(out, case.expected),
                    "archived_nearest_token_key": key if source == "archived" else None,
                }
        for _ in range(8):
            for graph in graphs.values():
                graph.replay()
        torch.cuda.synchronize()
        trace = capture({name: graph.replay for name, graph in graphs.items()})
        if not all(torch.equal(out, ref) for out, ref in outputs.values()):
            raise ValueError("Captured output changed during the guarded trace")
        intervals = parse_intervals(trace)
        data["cases"] = cases
        data["rows"].extend(intervals)
        data["guarded_timeline"] = trace


def report(raw, output):
    run = load(raw)
    if run["status"] != "complete":
        raise ValueError("Incomplete trace")
    counts = sorted({sum(e["cat"] == "kernel" for e in r["activities"]) for r in run["rows"]})
    count_text = ", ".join(str(n) for n in counts)
    lines = [
        "# Public vLLM kernel timeline",
        "",
        "Four shuffled, device-marker-delimited CUDA Graph replays per arm, with one fresh matched "
        f"routing seed ({run['input_seed']}). Times below are median GPU microseconds from CUPTI. "
        "Span runs from the start of the first public activity through the end of the last.",
        f"Observed kernel count per replay was {count_text} across {len(run['rows'])} intervals.",
        "",
        "| Configuration | Rows/expert | M/N/K, warps | Padded rows | Productive M tiles | "
        "Gate/up | Down | Alignment | Other stages¹ | GPU span |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("archived_16", "archived_17", "frozen_16", "frozen_17"):
        case = run["cases"][name]
        cfg, meta = case["config"], case["alignment"]
        rows = [r for r in run["rows"] if r["method"] == name]
        if len(rows) != 4:
            raise ValueError(name)
        g, d, a = [median(r["stage_us"][k] for r in rows) for k in ("gate_up", "down", "alignment")]
        other = median(
            sum(v for k, v in r["stage_us"].items() if k not in ("gate_up", "down", "alignment"))
            for r in rows
        )
        span = median(r["gpu_span_us"] for r in rows)
        config = "/".join(str(cfg["BLOCK_SIZE_" + k]) for k in "MNK")
        lines.append(
            f"| {name.split('_')[0]} | {case['rows_per_expert']} | {config}, {cfg['num_warps']} | "
            f"{meta['device_padded_rows']} | {meta['productive_row_tiles']} | {g:.1f} | "
            f"{d:.1f} | {a:.1f} | {other:.1f} | {span:.1f} |"
        )
    lines.extend(
        [
            "",
            "¹ Includes route-ID conversion, SwiGLU, output reduction and any helper activities. "
            "Kernel durations exclude gaps between launches. The raw trace retains all names, "
            "start times, grids, stream IDs, guards and durations. The first projection precedes "
            "SwiGLU and computes gate/up. The second follows it and computes down.",
            "",
        ]
    )
    for source in ("archived", "frozen"):
        groups = [[r for r in run["rows"] if r["method"] == f"{source}_{m}"] for m in (16, 17)]
        for stage in ("gate_up", "down"):
            events = [[e for e in g[0]["activities"] if e["role"] == stage][0] for g in groups]
            grids = [e["grid"][0] for e in events]
            ratio = median(r["stage_us"][stage] for r in groups[1]) / median(
                r["stage_us"][stage] for r in groups[0]
            )
            lines.append(
                f"- {source.capitalize()} {stage.replace('_', '/')} grid X "
                f"{grids[0]} → {grids[1]}, "
                f"kernel time {ratio:.3f}×."
            )
    lines += [
        "",
        "The measured public graph launches the stock weighted down epilogue. The separate "
        "alignment check uses the same native CUDA operator and configuration, and verifies every "
        "assignment against its original expert. The reported grid includes CTAs that can return "
        "before doing matrix arithmetic. Productive tiles count the device-produced expert blocks.",
        "",
        "Use the paired confirmation for the latency decision. This instrumented single-seed trace "
        "describes where GPU time was spent. [Raw guarded trace](raw/public_timeline.json.gz).",
        "",
        "```bash",
        "/tmp/phasemoe-prod-runtime/bin/python -m occupancy_cliff.profile_public "
        "--wheel /tmp/phasemoe-prod-0112 --output /tmp/timeline.json.gz --report /tmp/PROFILE.md",
        "```",
    ]
    with output.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--frozen", type=Path, default=ROOT / "occupancy_cliff/frozen.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1701)
    a = p.parse_args()
    if a.report.exists():
        p.error("Supply a new report path")
    record(a)
    report(a.output, a.report)
