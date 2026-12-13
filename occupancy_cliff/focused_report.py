"""Export all five trials of the wider search, including matched winner comparisons."""

import argparse
from pathlib import Path
from statistics import median

from occupancy_cliff.analyze import checked_samples, experiment, read, write_csv

HERE = Path(__file__).resolve().parent


def trials(path):
    raw = read(path)
    if raw["kind"] != "occupancy cliff focused confirmation":
        raise ValueError("Expected a completed focused confirmation")
    for row in raw["rows"]:
        row["group"] = "focused"
    _, changes = experiment(raw)
    paired = {r["seed"]: checked_samples(r) for r in raw["rows"]}
    index = {(r["seed"], r["scope"], r["arm"], r["mode"], r["clock"]): r for r in changes}
    for r in changes:
        seed, scope, arm, mode, clock = (r[k] for k in ("seed", "scope", "arm", "mode", "clock"))
        primary = index[seed, scope, "primary", mode, clock]
        r["delta_retained_vs_primary_pct"] = 100 * r["delta_us"] / primary["delta_us"]
        r["excess_us_retained_vs_primary_pct"] = 100 * r["excess_us"] / primary["excess_us"]
        # Both occupancy arms, all configurations and both modes appeared once
        # in every randomized round. Use those exact pairs at each endpoint.
        for m in ("16", "17"):
            inc = paired[seed][m, scope, "primary", mode, clock]
            cur = paired[seed][m, scope, arm, mode, clock]
            r[f"primary_over_arm_M{m}"] = median(a / b for a, b in zip(inc, cur))
            r[f"primary_minus_arm_M{m}_us"] = median(a - b for a, b in zip(inc, cur))
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE / "raw/focused_confirm.json.gz")
    parser.add_argument("--out", type=Path, default=HERE / "results/focused_trials.csv")
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_csv(args.out, trials(args.raw))
