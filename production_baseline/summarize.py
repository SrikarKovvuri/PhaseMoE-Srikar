"""Print median-of-trial medians and paired ratios from the published-backend comparison."""

import argparse
import gzip
import json
from collections import defaultdict
from statistics import median


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file")
    args = p.parse_args()
    with gzip.open(args.file, "rt") as stream:
        run = json.load(stream)
    print(
        "Status",
        run["status"],
        "one-time weight conversion us",
        run["one_time_weight_conversion_us"],
    )
    rows = defaultdict(list)
    for row in run["rows"]:
        rows[row["t"]].append(row)
    print(
        "T | mode | B us | F us | D us | upstream us | public us | staged us | "
        "staged/B | trial range | staged/F | staged/D"
    )
    for t, trials in sorted(rows.items()):
        for mode, prefix in (("eager", ""), ("graph", "graph_")):

            def values(name):
                return [median(r["timing"]["samples_us"][prefix + name]["event"]) for r in trials]

            def display(name):
                return (
                    f"{median(values(name)):.1f}"
                    if prefix + name in trials[0]["timing"]["samples_us"]
                    else "—"
                )

            def ratios(name):
                return [x / y for x, y in zip(values("staged"), values(name))]

            rb = ratios("B")

            def ratio(name):
                if prefix + name in trials[0]["timing"]["samples_us"]:
                    return f"{median(ratios(name)):.3f}"
                return "—"

            print(
                " | ".join(
                    [str(t), mode]
                    + [
                        display(name)
                        for name in ("B", "F", "D", "upstream", "public_api", "staged")
                    ]
                    + [ratio("B"), f"{min(rb):.3f}–{max(rb):.3f}", ratio("F"), ratio("D")]
                )
            )
    first = run["rows"][0]
    if "P" in first["timing"]["samples_us"]:
        print("Policy confirmation: tokens, mode, and adapter / policy on held-out trials")
        for t, trials in sorted(rows.items()):
            for prefix in ("", "graph_"):
                ratios = []
                for trial in trials:
                    samples = trial["timing"]["samples_us"]
                    ratios.append(
                        median(samples[prefix + "staged"]["event"])
                        / median(samples[prefix + "P"]["event"])
                    )
                print(t, prefix or "eager", [round(ratio, 4) for ratio in ratios])
    print("Profile counts", {name: len(seq) for name, seq in first["kernel_sequence"].items()})
    for name in ("upstream", "staged"):
        checks = [check[name] for row in run["rows"] for check in row["checks"]]
        print(
            name,
            len(checks),
            "passed staged tolerance",
            sum(c["staged_reference"]["passed"] for c in checks),
            "fraction different vs B",
            min(c["fraction_different_from_B"] for c in checks),
            max(c["fraction_different_from_B"] for c in checks),
            "max relative L2",
            max(c["staged_reference"]["relative_l2"] for c in checks),
        )


if __name__ == "__main__":
    main()
