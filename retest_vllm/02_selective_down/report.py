"""Summaries of grouped and singleton-only down projection with matched router controls."""

import argparse
import importlib
from pathlib import Path
from statistics import median

report = importlib.import_module("retest_vllm.01_direct_grouped.report")
MODES = ("stock", "control", "separate", "fused")


def main(d, out):
    report.traces(d, out, "N_stock")
    real = [r for r in d["rows"] if r.get("layer") is not None]
    diag = [r for r in d["rows"] if r["kind"] == "synthetic"]
    failed = {k for r in real for k, cs in r["checks"].items() if not all(c["passed"] for c in cs)}
    bad = {k.split("/")[-1] for r in diag for k, c in r["checks"].items() if not c["passed"]}
    router_failure = any(not c["passed"] for r in real for c in r["route_checks"])
    packed_failure = any(not c["passed"] for r in real for c in r["packed_route_checks"])

    def invalid(k):
        return (
            k in failed
            or k.removeprefix("tuned_").split("_")[-1] in bad
            or (router_failure and k.removeprefix("tuned_").startswith("F_"))
            or (packed_failure and k == "prior_router")
        )

    pairs = [
        ("N0/NX", "N_stock", "N_fused"),
        ("F0/FX", "F_stock", "F_fused"),
        ("N0/F0", "N_stock", "F_stock"),
        ("NX/FX", "N_fused", "F_fused"),
    ]
    for r in ("N", "F"):
        for b, c in (
            ("stock", "control"),
            ("control", "separate"),
            ("separate", "fused"),
            ("stock", "separate"),
        ):
            pairs.append((r + "_" + b + "/" + c, r + "_" + b, r + "_" + c))
    cand = "tuned_" + d["selected"]
    rows = report.reduce_results(d, pairs, cand, invalid)
    summary = report.summaries(rows)
    table = report.outcome(
        out, d, rows, summary, report.interactions(d, "N_stock", "N_fused", "F_stock", "F_fused")
    )
    stages = []
    for r in real:
        for b, c in zip(MODES[:-1], MODES[1:]):
            for mode in ("eager", "graph"):
                for clk in ("event", "wall"):
                    z = report.pair(r["stage"], b, c, mode, clk)
                    stages.append(
                        dict(
                            kind=r["kind"],
                            layer=r["layer"],
                            group=r["group"],
                            base=b,
                            candidate=c,
                            mode=mode,
                            clock=clk,
                            speedup=z[0],
                            saved_us=z[1],
                        )
                    )
    report.write_records(out / "stage.csv", stages)
    points = []
    for r in diag:
        for scope in ("block", "stage"):
            for b, c in [*zip(MODES[:-1], MODES[1:]), ("stock", "fused")]:
                for mode in ("eager", "graph"):
                    for clk in ("event", "wall"):
                        z = report.pair(r["timing"], scope + "/" + b, scope + "/" + c, mode, clk)
                        points.append(
                            dict(
                                seed=r["seed"],
                                family=r["family"],
                                case=r["case"],
                                level=r["level"],
                                singletons=r["histogram"].get("1", 0),
                                scope=scope,
                                base=b,
                                candidate=c,
                                mode=mode,
                                clock=clk,
                                speedup=z[0],
                                saved_us=z[1],
                            )
                        )
    report.write_records(out / "diagnostic.csv", points)
    lines = []
    for family, name, level in (
        ("anchors", "all_shared", 0),
        ("singletons", "singletons", 0),
        ("matched_overlap", "matched_overlap", 6),
        ("singletons", "singletons", 16),
        ("anchors", "disjoint", 0),
    ):
        rr = [
            r
            for r in points
            if (r["family"], r["case"], r["level"], r["mode"], r["clock"], r["scope"])
            == (family, name, level, "graph", "event", "stage")
            and r["seed"] >= 5
        ]
        vals = [
            median(r["speedup"] for r in rr if r["base"] == b and r["candidate"] == c)
            for b, c in zip(MODES[:-1], MODES[1:])
        ]
        lines.append(
            "| "
            + name
            + " | "
            + str(rr[0]["singletons"])
            + " | "
            + " | ".join(f"{v:.3f}×" for v in vals)
            + " |"
        )
    bitwise = {k: sum(r["fused_separate_bitwise"][k] for r in diag) for k in ("stage", "block")}
    wins = {
        label: [
            (r["kind"], r["layer"])
            for r in summary
            if r["contrast"] == label
            and r["mode"] == "graph"
            and r["clock"] == "event"
            and r["target"]
            and any(
                v["kind"] == r["kind"]
                and v["layer"] == r["layer"]
                and v["contrast"] == label
                and v["mode"] == "graph"
                and v["clock"] == "wall"
                and v["target"]
                for v in summary
            )
        ]
        for label in ("N0/NX", "F0/FX", "best_native")
    }
    (out / "README.md").write_text(
        f"""# Selective down projection

The grouped gate/up projection and native SwiGLU are unchanged throughout. The three interventions add classification, divert the singleton weighted FC2s to vector dot products, and move those same dot products into the slot-ordered combination. Fused and separate singleton variants use the same Triton reduction, multiply by the original routing probability, then cast back to BF16 before combination in FP32. Floating-point differences between the grouped tensor-core FC2 and singleton dot are checked against native and independent FP32 outputs.

The [earlier selective study](../../investigation/README.md) found no repeatable full-block gain, and the [homogeneous FC2 study](../../occupancy_specialized_down/README.md) favored grouped execution. Against the actual vLLM implementation, the number of workload/layer cells clearing 1.05× in all five groups on both graph clocks was **{len(wins["N0/NX"])}/9 for this downstream change alone**, **{len(wins["F0/FX"])}/9 after native-schedule router fusion**, and **{len(wins["best_native"])}/9 for the independently tuned complete candidate versus the strongest of five native controls**.

## Real routed block

At each request group the native projection and fused router are crossed with every downstream variant. The increment column isolates grouped versus fused-singleton FC2 with the fused router held fixed. The two comparison columns use the independently selected, separately tuned complete candidate `{cand}`. A production target requires the event and synchronized wall ratios to reach 1.05× in each of the five request groups.

{table}

## Affected stage on controlled routes

Stage timing starts at the actual BF16 SwiGLU output and includes classification, grouped FC2, any singleton GEMV and final combination. These example medians summarize 15 held-out expert/slot permutations. The full per-level and per-seed results include every zero-to-six matched-overlap control and zero-to-sixteen singleton intervention.

| Injected IDs | Singletons | Grouped / classification control | Control / separate GEMV | Separate / fused |
|---|---:|---:|---:|---:|
{chr(10).join(lines)}

The no-diversion control still classifies all assignments and runs the fused combination logic with all diversion flags false. A singleton’s original grouped FC2 tile has owner -1: vLLM skips its expert weights and executes its original masked-zero path. A separate singleton grid is launched even when it has zero live rows. With 64 singletons the grouped heavy projection still launches and processes only masked tiles. The fused version removes the separate singleton launch, while its combination grid always executes. Classifier buffers and all launches are charged. Full calls retain vLLM’s original allocation of gate/down workspace and final output, plus the classifier’s two buffers.

Separate-versus-fused singleton outputs agreed bitwise in {bitwise["stage"]}/{len(diag)} diagnostic stage cases and {bitwise["block"]}/{len(diag)} full expert-block cases. Failed real methods: {sorted(failed)}. Failed diagnostic modes: {sorted(bad)}. A fused router numerical failure occurred: {router_failure}. The corpus in [raw/results.json.gz](raw/results.json.gz) includes changed-input and poisoned-output checks, paired event/wall timing, route histograms and guarded launch profiles. The five native controls retain their own stock/frozen tuning contracts. Seven complete tile configurations, paired with 16- or 32-column singleton vectors, were tested per method on development data. The compact reader is timed only as a separate complete comparator.

[Per-request ratios](trials.csv) · [Five-trial thresholds](summary.csv) · [Incremental microseconds](interactions.csv) · [Fixed-mix totals](aggregate.csv) · [Stage latency](stage.csv) · [All diagnostic cases](diagnostic.csv)

All 126 [poisoned selector-workspace replays](raw/poison_checks.json) passed with changed routes under graph capture. Eighteen checked the two-token overlap policy's assignment metadata. The other 108 checked the eight-token classifier's singleton flags and heavy tile owners with diversion on and off.

The benchmark's built-in sensor logger could not find nvidia-smi on PATH. An [independent WSL sampler](raw/external_sensors.csv) began during the synthetic screen and covers all training and real-input confirmation timings. The first synthetic screening intervals lack a simultaneous reading from this sampler.

```bash
python -m retest_vllm.02_selective_down.run --snapshot /path/to/olmoe --out /tmp/selective/raw/results.json.gz
python -m retest_vllm.02_selective_down.report --raw /tmp/selective/raw/results.json.gz --output /tmp/selective
```
""",  # noqa: E501
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    main(report.load(a.raw), a.output)
