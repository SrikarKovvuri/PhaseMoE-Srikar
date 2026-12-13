"""Summarize the same-seed M16/M17 graph timing sensitivity."""

import argparse
from pathlib import Path
from statistics import median

from .report import csvfile, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw = read(args.raw / "endpoint_transfer.json.gz")
    assert raw["status"] == "complete" and len(raw["rows"]) == 5
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [dict(seed=r["seed"], **v) for r in raw["rows"] for v in r["comparisons"]]
    csvfile(args.out / "transfer_trials.csv", rows)
    checks = [v for r in raw["rows"] for v in r["checks"].values()]
    passed = sum(v["vs_default"]["passed"] and v["vs_fp32"]["passed"] for v in checks)
    lines = [
        "# Transferring the earlier public vLLM tiles",
        "",
        "Each trial times both uniform occupancies and all four policies together. "
        "Each row summarizes five trial medians. Columns give paired M17/M16 ratios "
        "and their observed range. Four added tokens preserve the 64-row X, expert and "
        "probability prefix. Both ends pay for native schedule preparation, FC1, SwiGLU, "
        "FC2, weighting and combination. Route IDs are supplied. The functional shipped "
        "default uses the native operator without a configuration override. The model "
        "factory owns the router and cannot replay these supplied endpoint IDs.",
        "",
        "| Tile policy | M16 event µs | M17 event µs | Event slowdown [range] | "
        "Increment µs | Graph wall slowdown [range] |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy in sorted({r["policy"] for r in rows}):
        r = [v for v in rows if v["policy"] == policy]
        event = [v for v in r if v["clock"] == "event"]
        wall = [v for v in r if v["clock"] == "wall"]

        def interval(data):
            vs = [v["slowdown"] for v in data]
            return f"{median(vs):.3f} [{min(vs):.3f}, {max(vs):.3f}]"

        lines.append(
            f"| {policy} | {median(v['m16_us'] for v in event):,.0f} | "
            f"{median(v['m17_us'] for v in event):,.0f} | {interval(event)} | "
            f"{median(v['extra_us'] for v in event):+.0f} | {interval(wall)} |"
        )
    lines.extend(
        [
            "",
            "Historical M16 used tile 16×64×64, group 8 and three stages. Historical "
            "M17 used 32×64×32, group 1 and two stages. The historical per-shape row "
            "uses the former on M16 and the latter on M17. Current fixed uses "
            "16×64×32, group 1 and two stages at both endpoints. Each override uses four warps.",
            "",
            f"{passed} of {len(checks)} graph outputs passed the shipped-output and "
            "independent FP32 checks. Trials use one stream, four warm-ups and 50 "
            "randomized graph event/wall rounds for seeds 5–9. [Raw archive]"
            "(../raw/endpoint_transfer.json.gz) · [Trial values](transfer_trials.csv)",
        ]
    )
    (args.out / "TRANSFER.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
