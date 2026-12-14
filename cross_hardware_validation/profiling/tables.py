"""Extract physical CUDA events and separate diagnostic timing domains."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from cross_hardware_validation.benchmarks.kernel.reduce import save

ROOT = Path(__file__).resolve().parents[1] / "results"


def unpack(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def profiles(root):
    for path in sorted((root / "kernel/profiles").glob("*.json.gz")):
        obj = unpack(path)
        if "medians" not in obj:
            continue
        for arm, profile in sorted(obj["medians"].items()):
            events = next(x["events"] for x in obj["samples"] if x["method"] == arm)
            shapes = []
            for e in events:
                if e["stage"] not in ("FC1", "FC2", "FC1+SwiGLU"):
                    continue
                grid = "x".join(map(str, e.get("grid", [])))
                rg = e.get("registers per thread", "?")
                sm = e.get("shared memory", "?")
                shapes.append(f"{e['stage']} {grid}/{rg}/{sm}")
            yield dict(
                gpu=root.name,
                shape=path.name.split(".")[0],
                arm=arm,
                launches=profile.get("kernels"),
                projection_us=profile.get("projection")
                or (
                    profile.get(events[0]["stage"])
                    if events[0]["kernel"].startswith("nvjet_sm90_")
                    else None
                ),
                selection_us=profile.get("selection"),
                metadata_us=profile.get("metadata"),
                fused_selector_us=profile.get("selection+metadata"),
                fc1_us=profile.get("FC1"),
                fc1_swiglu_us=profile.get("FC1+SwiGLU"),
                activation_us=profile.get("SwiGLU"),
                fc2_us=profile.get("FC2"),
                reduction_us=profile.get("reduction"),
                kernel_sum_us=profile["sum_us"],
                grid_registers_shared_bytes=" | ".join(shapes),
            )


def work(root):
    groups = defaultdict(list)
    for p in sorted((root / "kernel/raw").glob("*.json.gz")):
        if not p.name.startswith(("real_", "e", "overlap")):
            continue
        for row in unpack(p):
            count = row["occupancy"][0]
            shape = p.name.split(".")[0].split("_l")[0]
            if shape == "overlap":
                shape += "_" + str(count["duplicates"])
            if shape.startswith("e"):
                shape += "_" + row["family"]
            for key, stats in row["launch_from_dispatch"].items():
                if "useful_m" in stats:
                    groups[shape, key].append((count, stats))
    for (shape, arm), rows in sorted(groups.items()):
        counts, calls = zip(*rows, strict=True)
        yield dict(
            gpu=root.name,
            shape=shape,
            arm=arm,
            cases=len(rows),
            mean_assignments=mean(c["assignments"] for c in counts),
            mean_active=mean(c["active"] for c in counts),
            mean_duplicates=mean(c["duplicates"] for c in counts),
            mean_useful_m=mean(c["useful_m"] for c in calls),
            mean_useful_blocks=mean(c["useful_per_projection"] for c in calls),
            mean_grid_x=mean(c["grid_per_projection"][0] for c in calls),
            fallbacks=sum(c["fallback"] for c in calls),
            paths=json.dumps(Counter(c["path"] for c in calls), sort_keys=True),
        )


def forwards(root):
    for sub in ("serving", "boundary"):
        p = root / sub / "coverage.csv"
        if not p.exists():
            continue
        with p.open(encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                duration = float(r["model_us"])
                moe = float(r["moe_us"])
                n = int(r["invocations"]) / 16
                yield dict(
                    gpu=root.name,
                    study=sub,
                    variant=r["variant"],
                    family=r["family"],
                    concurrency=r["concurrency"],
                    diagnostic_forwards=n,
                    moe_us_per_forward=moe / n,
                    other_us_per_forward=(duration - moe) / n,
                    outside_us_per_forward=float(r["diagnostic_residual_us"]) / n,
                    moe_share=moe / duration,
                    eligible_share=r["eligible_time_fraction"],
                )


def main():
    out = ROOT / "comparison"
    out.mkdir(exist_ok=True)
    for name, fn in (("profiles", profiles), ("tiles", work), ("forwards", forwards)):
        save(out / (name + ".csv"), [r for d in ("l40s", "h100") for r in fn(ROOT / d)])


if __name__ == "__main__":
    main()
