"""Recheck generation gates and the first forced prefix without another GPU run."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from cross_hardware_validation.benchmarks.serving.common import read
from cross_hardware_validation.benchmarks.serving.gates import compare

BASE = Path(__file__).resolve().parent / "results"


def live(folder):
    """Compare response hashes on the same prompt and length during continuous scheduling."""
    trial = {}
    by_arm = defaultdict(lambda: defaultdict(list))
    for file in sorted((folder / "raw").glob("*_decode_c*.json.gz")):
        data = read(file)
        arm, c, i = data["variant"], data["concurrency"], data["repetition"]
        for req in data["requests"]:
            key = (req["id"], req["expected"])
            result = req["output_hash"]
            trial[arm, c, i, key] = result
            by_arm[arm, c][key].append(result)
    for (arm, c), arm_outputs in sorted(by_arm.items()):
        for (ref, size), reference in sorted(by_arm.items()):
            if c != size or ref >= arm:
                continue
            shared = set(reference) & set(arm_outputs)
            repeated = [k for k in shared if min(len(reference[k]), len(arm_outputs[k])) >= 2]
            stable = [
                k for k in repeated if len(set(reference[k])) == len(set(arm_outputs[k])) == 1
            ]
            differences = [
                h != trial[arm, c, rep, key]
                for (baseline, size, rep, key), h in trial.items()
                if (baseline, size) == (ref, c) and (arm, c, rep, key) in trial
            ]
            yield dict(
                stage=folder.name,
                concurrency=c,
                baseline=ref,
                variant=arm,
                paired_requests=len(differences),
                different=sum(differences),
                distinct_prompts=len(shared),
                repeated_prompts=len(repeated),
                unstable_baseline=sum(len(set(reference[k])) > 1 for k in repeated),
                unstable_variant=sum(len(set(arm_outputs[k])) > 1 for k in repeated),
                stable_both=len(stable),
                stable_different=sum(reference[k][0] != arm_outputs[k][0] for k in stable),
                no_common_output=sum(
                    not (set(reference[k]) & set(arm_outputs[k])) for k in repeated
                ),
            )


def teacher(screen):
    folder = screen / "gates"
    root = screen / "teacher"
    for name in "BCDE":
        if not (folder / f"{name}.json").is_file():
            continue
        rec = read(folder / f"{name}.json")
        if rec["auto_exact"]:
            continue
        failures = rec["auto"]["first_differences"]
        bad = min(failures, key=lambda x: x["step"])
        step, rid = bad["step"], bad["id"]
        for prev in range(1 + int(step > 0)):
            key = f"{name}_at{step}_prev{prev}"
            candidate = read(root / (key + ".json.gz"))["sample"]
            control = read(root / (key + ".stock.json.gz"))
            compared = compare(control["sample"], candidate)
            assert compared == control["comparison"]
            a, b = [
                next(r for r in batch["requests"] if r["id"] == rid)
                for batch in (control["sample"], candidate)
            ]
            assert len(a["tokens"]) == len(b["tokens"]) == prev + 1
            yield dict(
                arm=name,
                request=rid,
                natural_differences=len(failures),
                first_position=step + 1,
                forced_prefix=step - prev,
                final_stage="decode" if prev else "prefill",
                same_prefix=a["tokens"][:prev] == b["tokens"][:prev],
                original_auto=bad["stock"],
                original_variant=bad["variant"],
                forced_auto=a["tokens"][prev],
                forced_variant=b["tokens"][prev],
                tokens_equal=a["tokens"][prev] == b["tokens"][prev],
                max_logprob_delta=compared["max_abs_logprob"],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE / "serving")
    p.add_argument("--out", type=Path, default=BASE / "comparison")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = list(teacher(a.root / "screen"))
    observations = [
        row
        for stage in ("screen", "confirm", "replicate", "recheck")
        for row in live(a.root / stage)
    ]
    if observations:
        with (a.out / "live_agreement.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(observations[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(observations)
    if rows:
        with (a.out / "forced_prefix.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for base in ("screen", "confirm", "replicate", "recheck"):
        if not (a.root / base / "manifest.json").exists():
            continue
        summary = read(a.root / base / "audit.json")
        print(base, summary["trials"], "trials,", summary["failures"], "errors")
        for arm, gate in summary["gates"].items():
            print(arm, "admitted", gate["admitted"], "graph", gate["graph_ok"])
            for reference in ("auto", "triton"):
                test = gate.get(reference)
                if test:
                    assert test["tokens"] >= 1024
                    print(
                        reference,
                        "changed",
                        len(test["first_differences"]),
                        "max Δ logprob",
                        test["max_abs_logprob"],
                    )


if __name__ == "__main__":
    main()
