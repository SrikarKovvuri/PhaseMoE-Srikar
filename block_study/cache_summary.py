"""Build the cache-control and single-call kernel census from a completed GPU run."""

import argparse
import gzip
import json
from collections import Counter
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent
TOKENS = (1, 8, 32, 128)
SEEDS = (0, 11, 22)
CONTROLS = (
    "fixed",
    "change_input",
    "change_route",
    "rotate_input_address",
    "rotate_weights",
    "change_all",
)
VIEWS = (("eager", "", "wall"), ("graph", "graph_", "event"))
NAMES = {
    "B0": "Historical grouped",
    "metadata_B": "Tuned grouped prep",
    "metadata_F": "Fused prep",
    "B": "Tuned grouped, eager",
    "graph_B": "Tuned grouped, graph",
    "F": "Fused grouped, eager",
    "graph_F": "Fused grouped, graph",
    "D": "Direct, eager",
    "graph_D": "Direct, graph",
    "B3": "Precomputed grouped, eager",
    "B4": "Precomputed grouped, graph",
}


def arms(t):
    return ("B", "F", "D") if t <= 32 else ("B", "F")


def canonical_times(data):
    """Require the full paired grid before deriving per-seed medians."""
    times, seen = {}, set()
    for row in data["rows"]:
        key = row["t"], row["seed"], row["mode"]
        if key in seen:
            raise ValueError(f"Duplicate row {key}")
        seen.add(key)
        order = row["timing"]["orders"]
        samples = row["timing"]["samples_us"]
        labels = {prefix + arm for _, prefix, _ in VIEWS for arm in arms(row["t"])}
        if (
            set(samples) != labels
            or len(order) != 24
            or any(Counter(o) != Counter(labels) for o in order)
        ):
            raise ValueError(f"Unexpected paired sample layout in {key}")
        for label, metrics in samples.items():
            for clock in ("wall", "submit", "event"):
                values = metrics[clock]
                if len(values) != len(order) or not all(isfinite(v) and v > 0 for v in values):
                    raise ValueError(f"Invalid {label}/{clock} samples in {key}")
                times[(*key, label, clock)] = median(values)
    if seen != set(product(TOKENS, SEEDS, CONTROLS)):
        raise ValueError("Incomplete or unexpected cache-control cases")
    return times


def ratios(times, t, numerator, denominator, clock):
    """Compare methods or controls within the same route/input trial."""
    mode_a, arm_a = numerator
    mode_b, arm_b = denominator
    return [
        times[t, seed, mode_a, arm_a, clock] / times[t, seed, mode_b, arm_b, clock]
        for seed in SEEDS
    ]


def profile_section(profiles, choices):
    lines = [
        "## One-call kernel census",
        "",
        "Each cell counts device kernel activities observed by CUPTI after warm-up. "
        "The graph rows count constituent GPU kernels inside a replay. "
        "CUDA memsets, memory copies, and host API calls have separate trace categories.",
        "",
        "| Profile | " + " | ".join(f"T={t}" for t in TOKENS) + " |",
        "|---|" + "---:|" * len(TOKENS),
    ]
    counts = {}
    checks, unavailable = [], []
    for t in TOKENS:
        profiles_at_t = profiles[str(t)]
        for k, prof in profiles_at_t.items():
            events = prof["kernels"]
            if len(events) != prof["count"]:
                raise ValueError(f"Count/list mismatch, T={t} {k}")
            counts[t, k] = len(events)

        def confirm(k, expected):
            actual = counts[t, k]
            if actual == 0:
                unavailable.append(f"T={t} {k}")
            elif actual != expected:
                checks.append(f"T={t} {k} recorded {actual}, expected {expected}")

        for k in ("B3", "B4", "D", "graph_D"):
            if (t, k) in counts:
                confirm(k, 3)
        for k in ("B", "F"):
            prep_count = counts[t, "metadata_" + k]
            if prep_count > 0:
                confirm(k, prep_count + 3)
                confirm("graph_" + k, prep_count + 3)
            else:
                unavailable.append(f"T={t} metadata_{k}")
        variant = choices[str(t)]
        expected_f = 3 if variant.startswith("three") else 2 if variant.startswith("two") else 1
        confirm("metadata_F", expected_f)
        for k in ("B0", "B", "F", "B3"):
            events = sorted(profiles_at_t[k]["kernels"], key=lambda event: event["ts_us"])
            if not events:
                unavailable.append(f"T={t} {k}")
            elif [e["name"] for e in events[-3:]] != ["_gate_up", "_down", "_combine"]:
                checks.append(f"T={t} {k} has unexpected final grouped kernel names")
    for k, display in NAMES.items():
        entries = [str(counts[t, k]) if (t, k) in counts else "—" for t in TOKENS]
        lines.append(f"| {display} | " + " | ".join(entries) + " |")
    lines.append("")
    if checks or unavailable:
        if checks:
            lines.append("The kernel census found discrepancies. " + ". ".join(checks) + ".")
        if unavailable:
            lines.append(
                "No device events were recorded for "
                + ", ".join(sorted(set(unavailable)))
                + ". That trace cannot verify a launch count."
            )
    else:
        lines.append(
            "In every profiled batch, B and F show exactly their isolated metadata kernels plus "
            "gate/up, down and combine. Direct and precomputed grouped execution each show three "
            "compute kernels. The graph and eager kernel counts agree."
        )
    lines += [
        "",
        "The historical call increased peak PyTorch-allocated memory by "
        + ", ".join(
            f"{profiles[str(t)]['B0']['additional_peak_bytes']:,} bytes at T={t}" for t in TOKENS
        )
        + ". These increments exclude previously allocated weights, workspaces and graph pools.",
    ]
    return lines


def cache_sections(times):
    lines = [
        "## Cache controls",
        "",
        "All cases use a high-overlap route with eight active experts. Each cell reports "
        "control latency / fixed latency, as the median of three seed ratios [minimum, maximum]. "
        "A ratio above 1 means the control took longer. The fixed column gives the median "
        "of the three fixed trial medians in microseconds. B is tuned grouped, F is fused "
        "metadata with grouped compute, and D is direct-indexed execution.",
        "",
        "Within each round every method sees the same inputs in randomized order. Each seed "
        "has 24 paired rounds per control. Controls run in a fixed sequence, so comparisons "
        "can include clock or thermal drift. Input changes and synchronization before each "
        "method fall outside timing. Every control refreshes its activation buffer before the "
        "timed call, which can warm those inputs.",
        "",
        "The controls change activation values at a fixed address, routes and routing weights, "
        "the input address while keeping the values fixed, or a complete weight bank. All-changed "
        "alternates input and weight addresses, input values, and routes. Each input/weight "
        "pair also has its own graph and intermediate buffers. Each bank stays selected for "
        "the entire randomized method round. Cache contents can persist between method calls.",
    ]
    for mode, prefix, clock in VIEWS:
        title = "Eager synchronized wall latency" if mode == "eager" else "CUDA Graph event latency"
        lines += [
            "",
            "### " + title,
            "",
            "| T | Arm | Fixed µs | Values | Route | Input address | Weight bank | All changed |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for t in TOKENS:
            for arm in arms(t):
                label = prefix + arm
                fixed = median(times[t, seed, "fixed", label, clock] for seed in SEEDS)
                cells = []
                for control in CONTROLS[1:]:
                    values = ratios(times, t, (control, label), ("fixed", label), clock)
                    cells.append(f"{median(values):.2f} [{min(values):.2f}, {max(values):.2f}]")
                lines.append(f"| {t} | {arm} | {fixed:.1f} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Does the advantage over tuned grouped survive rotation?",
        "",
        "Each cell lists token counts at which all three seeds reach 1.05× over tuned grouped. "
        "The comparison uses methods within a control and uses the clock named in its row.",
        "",
        "| Clock | Candidate | Fixed | Alternate weights | All changed |",
        "|---|---|---|---|---|",
    ]
    for mode, prefix, clock in VIEWS:
        for arm in ("F", "D"):
            wins = []
            for control in ("fixed", "rotate_weights", "change_all"):
                tokens = [
                    str(t)
                    for t in TOKENS
                    if arm in arms(t)
                    and min(
                        ratios(times, t, (control, prefix + "B"), (control, prefix + arm), clock)
                    )
                    >= 1.05
                ]
                wins.append(", ".join(tokens) or "None")
            clock_name = "Eager wall" if mode == "eager" else "Graph event"
            lines.append(f"| {clock_name} | {arm} | " + " | ".join(wins) + " |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE / "raw/cache.json.gz")
    parser.add_argument("--output", type=Path, default=BASE / "CACHE.md")
    args = parser.parse_args()
    with gzip.open(args.input, "rt") as stream:
        data = json.load(stream)
    if data["status"] != "complete" or data["kind"] != "cache controls and CUPTI":
        raise ValueError("Expected a complete diagnostics run")
    times = canonical_times(data)
    lines = [
        "# Launch counts and cache controls",
        "",
        f"Measured on {data['device']} using PyTorch "
        f"{data['torch']}, Triton {data['triton']}, and CUDA runtime {data['cuda']}.",
        "",
    ]
    frozen = json.loads((BASE.parent / "metadata_fusion/frozen.json").read_text())
    lines.extend(profile_section(data["profiles"], frozen["choices"]))
    lines.append("")
    lines.extend(cache_sections(times))
    lines += [
        "",
        "## Reproduce",
        "",
        "```sh",
        "python block_study/diagnostics.py --output runs/cache.json.gz",
        "python block_study/cache_summary.py --input runs/cache.json.gz --output runs/CACHE.md",
        "```",
        "",
        "The [raw result](raw/cache.json.gz) includes each profiled kernel name, launch grid, "
        "stream, timestamp and duration, allocator peak increments, paired order and all "
        "three timing clocks. The [telemetry](raw/cache.json.telemetry.csv) records the "
        "laptop operating state.",
    ]
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    count = sum(len(group) for group in data["profiles"].values())
    print(f"Summarized {len(data['rows'])} controls and {count} profiles")


if __name__ == "__main__":
    main()
