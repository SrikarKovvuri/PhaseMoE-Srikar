"""Regenerate the cross-device block results from frozen summaries, on CPU."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
KEYS = [
    "real_t2",
    *(
        f"real_t2_{s}"
        for s in (
            "shared",
            "disjoint",
            "decode",
            "prefill",
            "templated",
            "varied",
            "layer0",
            "layer8",
            "layer15",
        )
    ),
    "real_t8",
    *(f"overlap_{i}" for i in range(9)),
    *(
        f"e{e}_t{e // 32}_{d}"
        for e in (64, 128, 256)
        for d in ("disjoint", "uniform", "moderate", "identical")
    ),
]


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table(headings, body):
    def row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return [row(headings), row(["---"] * len(headings)), *map(row, body), ""]


def ratio(r):
    if not r or not r["production_speedup"]:
        return "—"
    return f"{float(r['production_speedup']):.3f}×" + (" †" if r["strong"] == "True" else "")


def device(folder):
    gpu = folder.parent.name.upper()
    selection = json.loads((folder / "selection.json").read_text())
    audit = json.loads((folder / "audit.json").read_text())
    assert not selection["smoke"] and audit["real_t2_cases"] == 60
    factory = json.loads((folder / "factory_real_64_0.json").read_text())
    backend = factory["automatic"]["backend"]
    summary = rows(folder / "summary.csv")
    index = {(r["workload"], r["arm"], r["clock"]): r for r in summary}
    labels = [k for k in KEYS if (k, "A", "event") in index]
    yield f"## {gpu} · {backend}"
    yield ""
    yield f"[Raw and reduced results](../{folder.parent.name}/kernel/)"
    yield ""
    for clock in ("event", "wall"):
        yield f"### {clock.capitalize()} timing"
        yield ""
        body = []
        for k in labels:
            control = index[k, "A", clock]
            t = control["production_us"]
            values = [ratio(index.get((k, a, clock))) for a in ("shipped", "A", "B", "C", "D", "E")]
            body.append([k, control["cases"], f"{float(t):.2f}" if t else "—", *values])
        yield from table(["Workload", "N", "Control µs", "Shipped Triton", *"ABCDE"], body)
    yield "### T2 paired contrasts"
    yield ""
    body = []
    for r in rows(folder / "intervals.csv"):
        if r["workload"] != "real_t2" or r["clock"] != "event":
            continue
        body.append(
            [
                r["baseline"],
                r["arm"],
                f"{float(r['saved_us']):+.2f}",
                *(
                    f"{float(r[k]):.4f}"
                    for k in ("speedup", "low", "high", "min_group", "max_group")
                ),
            ]
        )
    yield from table(
        [
            "Control",
            "Variant",
            "Saved µs",
            "Ratio",
            "95% low",
            "95% high",
            "Worst group",
            "Best group",
        ],
        body,
    )
    yield "### Real workloads passing the strict five-group test"
    yield ""
    wins = [
        f"{r['workload']} ({r['arm']})"
        for r in summary
        if r["clock"] == "event"
        and r["workload"].startswith("real_")
        and r["strong"] == "True"
        and r["arm"] in ("B", "C", "D", "E")
    ]
    yield ", ".join(wins) if wins else "None."
    yield ""


def main():
    text = [
        "# Routed block confirmation",
        "",
        "Each cell divides the mean of control case medians by the variant mean. "
        "The production control uses the automatic backend. On Triton it takes the faster "
        "unchanged result per case between the shipped tile and frozen A. "
        "A value above one favors the variant. A dash means unavailable or ineligible. "
        "See the [key and protocol](../../benchmarks/kernel/README.md).",
        "",
        "A dagger marks the 1.05× rule on both clocks in all five groups of a five-case "
        "workload with 50 rounds. Larger aggregates pool cases, so the separate list of "
        "qualifying real workloads checks the constituent five-case cells. "
        "A uniform bank has 25 seeds with 25 rounds apiece. These exploratory results "
        "and the three-seed stress cases cannot pass the five-group test.",
        "",
        "Matched variants end in m. They use A's expert geometry. The separate arm "
        "splits parallel routing and building. Comparing it with Em isolates the value "
        "of emitting the schedule inside the selector. The intervals use whole group "
        "resampling and have no adjustment for testing multiple comparisons.",
        "",
    ]
    for name in ("l40s", "h100"):
        directory = ROOT / name / "kernel"
        if (directory / "intervals.csv").exists():
            text.extend(device(directory))
    out = ROOT / "comparison"
    out.mkdir(exist_ok=True)
    (out / "kernel.md").write_text("\n".join(text).rstrip() + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
