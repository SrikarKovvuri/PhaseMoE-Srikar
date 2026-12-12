"""Build the cache-control and single-call kernel census from a completed GPU run."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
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
        "## Original one-call kernel census",
        "",
        "Each cell counts device kernel activities observed by CUPTI after warm-up. "
        "The graph rows count constituent GPU kernels inside a replay. "
        "A copy helper called `memcpy32_post` is itself recorded in the kernel category. "
        "Ordinary memory-copy and memset activities and host API calls have separate categories.",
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


def guarded_section(run, choices):
    if run["kind"] != "guarded kernel census" or run["status"] != "complete":
        raise ValueError("Incomplete guarded census")
    counts, helper_names = defaultdict(list), set()
    rows = {row["t"]: row for row in run["rows"]}
    if set(rows) != {1, 128}:
        raise ValueError("Missing guarded cases")
    for t, row in rows.items():
        events = row["events"]
        for item in row["schedule"]:
            tag, key = item["tag"], item["method"]
            markers = [
                e
                for e in events
                if e["name"] in ("_profile_guard_open", "_profile_guard_close")
                and e["grid"][0] == tag
            ]
            if [e["name"] for e in markers] != ["_profile_guard_open", "_profile_guard_close"]:
                raise ValueError(f"Missing or reordered device markers for T={t} tag={tag}")
            opened, closed = markers
            inside = [e for e in events if opened["ts_us"] < e["ts_us"] < closed["ts_us"]]
            if any(e["name"].startswith("_profile_guard") for e in inside):
                raise ValueError(f"Nested markers for T={t} tag={tag}")
            if any(e["ts_us"] + e["dur_us"] > closed["ts_us"] + 0.1 for e in inside):
                raise ValueError(f"Activity crossed the closing marker for T={t} tag={tag}")
            kernels = [e["name"] for e in inside if e["cat"] == "kernel"]
            helpers = [name for name in kernels if name.startswith(("memcpy", "memset"))]
            helper_names.update(helpers)
            names = [name for name in kernels if name not in helpers]
            copies = sum(e["cat"] != "kernel" for e in inside)
            counts[t, key].append((len(names), len(helpers), copies))
            if key in ("B0", "B", "graph_B", "F", "graph_F", "B3", "B4"):
                if names[-3:] != ["_gate_up", "_down", "_combine"]:
                    raise ValueError(f"Unexpected grouped compute sequence for T={t} {key}")
            if key in ("D", "graph_D") and names != [
                "_direct_gate_up",
                "_direct_down",
                "_ordered_combine",
            ]:
                raise ValueError(f"Unexpected direct compute sequence for T={t} {key}")
            if key == "metadata_F":
                variant = choices[str(t)]
                expected = {
                    "block": ["_block"],
                    "warp": ["pack_warp"],
                    "two": ["_chunk", "_finish"],
                    "three": ["_chunk", "_prefix", "_scatter"],
                }
                prefix = next(p for p in expected if variant.startswith(p))
                if names != expected[prefix]:
                    raise ValueError(f"Guarded metadata disagrees with {variant}")
    lines = [
        "## Guarded follow-up",
        "",
        "A second capture places each invocation between open and close kernels on the "
        "execution stream. Each marker's grid dimension identifies its call. Four shuffled "
        "repetitions exercised every arm at T=1 and T=128. The table lists algorithm kernels, "
        "copy-helper kernels and separate memory activities per call in that order. "
        "All four counts agreed for each listed method.",
        "",
        "| Method | T=1 | T=128 |",
        "|---|---:|---:|",
    ]
    for k, name in NAMES.items():
        cells = []
        for t in (1, 128):
            if t == 128 and k in ("D", "graph_D"):
                cells.append("—")
                continue
            trial_counts = counts[t, k]
            if len(trial_counts) != 4 or len(set(trial_counts)) != 1:
                raise ValueError(f"Missing or inconsistent guarded repetitions for T={t} {k}")
            cells.append(" / ".join(map(str, trial_counts[0])))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    helpers = ", ".join(f"`{name}`" for name in sorted(helper_names)) or "none"
    graph_b, graph_helpers, _ = counts[1, "graph_B"][0]
    meta, _, _ = counts[128, "metadata_F"][0]
    lines += [
        "",
        f"The observed copy-helper kernel names were {helpers}. "
        f"At T=1 graph B has {graph_b} algorithm kernels and {graph_helpers} copy-helper "
        f"kernels. At T=128 the guarded trace verifies all {meta} kernels from the frozen "
        "metadata implementation and all three precomputed grouped stages, beginning with "
        "`_gate_up`. Profiling and latency use separate runs.",
        "",
        "The [guarded raw data](raw/guarded.json.gz) retain the marker grid, call "
        "schedule and all recorded kernel, memcpy and memset activities.",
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
    parser.add_argument("--guarded", type=Path, default=BASE / "raw/guarded.json.gz")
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
    with gzip.open(args.guarded, "rt") as stream:
        guard = json.load(stream)
    lines.append("")
    lines.extend(guarded_section(guard, frozen["choices"]))
    lines.append("")
    lines.extend(cache_sections(times))
    lines += [
        "",
        "## Reproduce",
        "",
        "```sh",
        "python block_study/diagnostics.py --output runs/cache.json.gz",
        "python block_study/profile_guarded.py --output runs/guarded.json.gz",
        "python block_study/cache_summary.py --input runs/cache.json.gz "
        "--guarded runs/guarded.json.gz --output runs/CACHE.md",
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
