"""Offline paired reduction of live Qwen block timings with a separate supplied-ID study."""

import argparse
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .benchmarks.kernel.design import PRIMARY, center, collapsed, occupancy, read, save
from .rebatch import METHODS

BASE = Path(__file__).resolve().parent
ARMS = ("A", "N", "Bm", "Cm", "Dm", "Em", "B", "C", "D", "E")
PAIRS = (
    "A/E",
    "A/D",
    "A/C",
    "B/C",
    "B/D",
    "B/E",
    "C/D",
    "D/E",
    "N/D",
    "N/E",
    "Bm/Cm",
    "Cm/Dm",
    "Dm/Em",
)
COLORS = dict(A="#213958", B="#c77822", C="#6656ab", D="#167e9c", E="#008162", N="#888b94")


def table(out, data):
    assert data
    with out.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def aggregate(rows, arm, clock="event"):
    return mean(center(r, arm, clock) for r in rows)


def verify(row):
    assert row["passed"] and all(ch["passed"] for ch in row["checks"].values())
    assert row["active"] == occupancy(row["ids"])["active"]
    assert row["rounds"] >= 30
    for arm, check in row["checks"].items():
        for key in (check, check.get("capture", check)):
            assert key["ordered_ids_exact"] and key["probabilities_close"]
        for clock in ("event", "wall"):
            sample = row["timing"]["samples_us"][arm + "/graph"][clock]
            assert len(sample) == row["rounds"] and all(math.isfinite(t) and t > 0 for t in sample)


def report_pairs(rows, tag):
    d = collapsed(rows)
    saved = []
    for pair in PAIRS:
        ref, arm = pair.split("/")
        for clock in ("event", "wall"):
            v = d[clock]["comparisons"][pair]
            delta = [center(r, ref, clock) - center(r, arm, clock) for r in rows]
            left = np.array(d[clock]["group_latency_us"][ref])
            right = np.array(d[clock]["group_latency_us"][arm])
            idx = np.random.default_rng(956).integers(len(left), size=(10000, len(left)))
            ratios = left[idx].sum(1) / right[idx].sum(1)
            saved.append(
                dict(
                    split=tag,
                    baseline=ref,
                    arm=arm,
                    clock=clock,
                    cases=len(rows),
                    mean_saved_us=mean(delta),
                    worst_case_us=min(delta),
                    best_case_us=max(delta),
                    ratio=left.mean() / right.mean(),
                    group_median=v["median_speedup"],
                    low=np.quantile(ratios, 0.025),
                    high=np.quantile(ratios, 0.975),
                    min_group=v["min_speedup"],
                    max_group=v["max_speedup"],
                    wins=v["wins"],
                    groups=len(left),
                    all_105=pair in d["all_groups_both_clocks_1_05"],
                    group_ratios=" ".join(f"{x:.7f}" for x in v["group_speedup"]),
                )
            )
    return saved


def natural(folder, tag, layers):
    raw = [read(f) for f in sorted((folder / "natural").glob("*.json.gz"))]
    n = 5 if tag == "heldout" else 4
    assert len(raw) == len(layers) * 4 * n
    assert {(r["layer"], r["group"], r["step"]) for r in raw} == {
        (layer, g, s) for layer in layers for g in range(n) for s in (1, 16, 64, 128)
    }
    for r in raw:
        verify(r)
        assert r["t"] == 8 and not r["routed_only"] and len(set(r["source"])) == 8
        assert all("capture" in c and c["shared_exact"] for c in r["checks"].values())
    return [r for r in raw if r["layer"] in PRIMARY], raw


def overview(rows, label):
    return dict(
        label=label,
        cases=len(rows),
        t=rows[0]["t"],
        overlap=mean(r["overlap"] for r in rows),
        active=mean(r["active"] for r in rows),
        **{
            arm + "_" + c: aggregate(rows, arm, c) if arm in rows[0]["checks"] else ""
            for arm in ARMS
            for c in ("event", "wall")
        },
    )


def results(root, out):
    selection = read(root / "selection.json")
    first = root / "heldout"
    primary, all_cases = natural(first, "heldout", selection["layers"]["timed"])
    safety = read(first / "safety.json")
    assert all(r["passed"] for r in safety)
    rows = [overview(primary, "primary")]
    for key in ("layer", "step", "group"):
        for value in sorted({r[key] for r in all_cases}):
            src = all_cases if key == "layer" else primary
            rows.append(overview([r for r in src if r[key] == value], f"{key}_{value}"))
    pairs = report_pairs(primary, "heldout")
    after_first = [r for r in primary if r["step"] != 1]
    rows.append(overview(after_first, "excluding_first"))
    pairs.extend(report_pairs(after_first, "excluding_first"))
    if (root / "unseen/status.json").exists():
        repeat, _ = natural(root / "unseen", "unseen", PRIMARY)
        rows.append(overview(repeat, "unseen"))
        pairs.extend(report_pairs(repeat, "unseen"))
    table(out / "blocks.csv", rows)
    table(out / "paired.csv", pairs)
    scaling = defaultdict(list)
    for f in sorted((first / "scaling").glob("*.json.gz")):
        r = read(f)
        verify(r)
        scaling[r["t"]].append(r)
    scaling[8] = [r for r in primary if r["step"] == 1 and r["layer"] in (0, 19, 39)]
    assert set(scaling) == {1, 2, 3, 4, 6, 7, 8, 9, 12, 16, 32, 64}
    lines = []
    for t, samples in sorted(scaling.items()):
        entry = overview(samples, "scaling")
        for a in ("A", "N", "B", "C", "D", "E"):
            info = samples[0]["dispatch"][a]
            assert all(r["dispatch"][a]["path"] == info["path"] for r in samples)
            assert all(r["dispatch"][a]["active"] == info["active"] for r in samples)
            entry[a + "_path"] = info["path"]
            entry[a + "_eligible"] = info["active"]
        lines.append(entry)
    table(out / "scaling.csv", lines)
    evidence = all_cases + [r for t, s in scaling.items() if t != 8 for r in s]
    save(
        out / "block_audit.json",
        dict(
            selection_sha256=hashlib.sha256((root / "selection.json").read_bytes()).hexdigest(),
            independent_groups=5,
            safety_checks=len(safety),
            heldout_cases=len(evidence),
            checked_arm_cases=sum(len(r["checks"]) for r in evidence),
            changed_inputs=sum(
                "changed_input" in c for r in evidence for c in r["checks"].values()
            ),
            independent=sum("independent" in c for r in evidence for c in r["checks"].values()),
            fc_pairs=sum("fc_exact" in c for r in evidence for c in r["checks"].values()),
            route_matches=sum("capture" in c for r in all_cases for c in r["checks"].values()),
            replay_count=sum(r["rounds"] * len(r["checks"]) for r in evidence),
        ),
    )
    return primary, lines


def controls(root, out):
    rows = []
    partition = defaultdict(list)
    later = defaultdict(list)
    for f in sorted((root / "controls").glob("*.json.gz")):
        if f.name.startswith("failed"):
            continue
        for r in read(f):
            verify(r)
            if f.name.startswith("late_l"):
                assert not r["routed_only"]
                later[r["t"]].append(r)
                continue
            assert r["routed_only"]
            rows.append(r)
            if r["family"] == "partition":
                partition[r["layer"], r["step"]].append(r)
    if not rows:
        return
    if later:
        assert set(later) == {1, 2, 3, 4, 6, 7, 8, 9, 12, 16, 32, 64}
        assert all(len(v) == (15 if t <= 9 else 3) for t, v in later.items())
        table(
            out / "late_scaling.csv",
            [overview(data, "step64") for _, data in sorted(later.items())],
        )
    assert set(partition) == {(layer, step) for layer in PRIMARY for step in (1, 16, 64, 128)}
    for cases in partition.values():
        by = {k: [r for r in cases if r["route"] == k] for k in METHODS}

        def assignments(batches):
            result = {
                req: ids
                for b in batches
                for req, ids in zip(b["request_ids"], b["ids"], strict=True)
            }
            assert len(result) == 40 and len(batches) == 5
            return result

        baseline = assignments(by["random"])
        for data in by.values():
            assert assignments(data) == baseline
    by_method = defaultdict(list)
    for r in rows:
        key = f"{r['family']}_{r['width']}_{r['route']}"
        by_method[key].append(r)
    for g in range(5):
        pairs = [r for r in rows if r["family"] != "partition" and r["group"] == g]
        assert len(pairs) == 4
        assert {(r["family"], r["width"], r["route"]) for r in pairs} == {
            ("width", 512, "uniform"),
            ("width", 1024, "uniform"),
            ("route", 512, "uniform"),
            ("route", 512, "learned"),
        }
        assert len({(r["x_sha256"], r["weights_sha256"]) for r in pairs}) == 1
        assert len({r["ids_sha256"] for r in pairs if r["route"] == "uniform"}) == 1
    table(
        out / "controls.csv",
        [
            dict(
                **overview(data, key),
                cosine=mean(r["cosine"] for r in data) if key.startswith("partition") else "",
            )
            for key, data in by_method.items()
        ],
    )
    table(
        out / "partition_cases.csv",
        [
            dict(
                **overview([r], r["route"]),
                layer=r["layer"],
                step=r["step"],
                group=r["group"],
                cosine=r["cosine"],
            )
            for data in partition.values()
            for r in data
        ],
    )


def plots(rows, grid, folder):
    import matplotlib.pyplot as plt

    folder.mkdir(exist_ok=True, parents=True)
    x = np.arange(len(grid))
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    for a, label in zip("BCDE", ("Direct", "Native grouped", "Builder", "Owner"), strict=True):
        y = [r["A_event"] / r[a + "_event"] if r[a + "_eligible"] else np.nan for r in grid]
        axes[0].plot(x, y, marker="o", color=COLORS[a], label=label)
        axes[1].plot(
            x,
            [r[a + "_event"] if r[a + "_eligible"] else np.nan for r in grid],
            marker="o",
            color=COLORS[a],
        )
    axes[0].axhline(1, color=COLORS["A"], linestyle="--")
    axes[0].set_title("First decode step · complete sublayer vs automatic vLLM", loc="left")
    axes[0].set_ylabel("Speedup (×)")
    axes[0].legend(ncol=4, frameon=False)
    axes[1].set_title("Direct and grouped latency across the native dispatch boundary", loc="left")
    axes[1].plot(x, [r["N_event"] for r in grid], "--", color=COLORS["A"], label="Unchanged Triton")
    axes[1].set(yscale="log", ylabel="GPU µs, log scale", xlabel="Executed tokens (T)")
    ticks = [60, 100, 150, 200, 300, 500, 800]
    axes[1].set_yticks(ticks, [str(t) for t in ticks])
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xticks(x, [r["t"] for r in grid])
        ax.axvline(6.5, linestyle=":", color="#64748b")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(folder / "crossover.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharex=True)
    for ax, ref, arm in zip(axes, ("A", "B"), ("E", "C"), strict=True):
        for layer in PRIMARY:
            data = [r for r in rows if r["layer"] == layer]
            ax.scatter(
                [r["overlap"] * 100 for r in data],
                [center(r, ref, "event") / center(r, arm, "event") for r in data],
                label=str(layer),
                alpha=0.72,
                s=25,
            )
        ax.set_title("Owner vs automatic" if ref == "A" else "Native grouped vs direct")
        ax.axhline(1, ls="--", color="#64748b")
        ax.set_xlabel("Repeated assignments (%)")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("GPU event speedup (×)")
    axes[1].legend(title="Layer", frameon=False)
    fig.savefig(folder / "overlap.png", dpi=160)
    plt.close(fig)


def supplements(out, folder):
    import matplotlib.pyplot as plt

    def records(name):
        path = out / (name + ".csv")
        if path.exists():
            with path.open() as f:
                return list(csv.DictReader(f))
        return []

    def ratio(r, ref, arm, clock="event"):
        return float(r[ref + "_" + clock]) / float(r[arm + "_" + clock])

    pairs = records("paired")
    if any(r["split"] == "unseen" for r in pairs):
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), layout="constrained", sharey=True)
        for ax, clock in zip(axes, ("event", "wall"), strict=True):
            for side, tag in enumerate(("heldout", "unseen")):
                for i, label in enumerate(("A/C", "A/D", "A/E", "D/E", "N/E")):
                    ref, method = label.split("/")
                    record = next(
                        r
                        for r in pairs
                        if r["split"] == tag
                        and r["clock"] == clock
                        and r["baseline"] == ref
                        and r["arm"] == method
                    )
                    y = 4 - i + (0.13 if not side else -0.13)
                    color = ("#355797", "#007961")[side]
                    x = float(record["ratio"])
                    ax.plot(
                        [float(record["min_group"]), float(record["max_group"])],
                        [y, y],
                        color=color,
                        lw=2,
                    )
                    ax.scatter(
                        x,
                        y,
                        color=color,
                        s=38,
                        marker="os"[side],
                        label=("Held out · 5 groups", "Fresh · 4 groups")[side] if i == 0 else None,
                    )
            ax.axvline(1, color="#64748b", linestyle="--")
            ax.axvline(1.05, color="#bbbbbb", linestyle=":")
            ax.set_yticks(
                range(5),
                [
                    "Triton / owner",
                    "Builder / owner",
                    "Auto / owner",
                    "Auto / builder",
                    "Auto / native",
                ],
            )
            ax.set_xlabel("Speedup (×) · lines span request groups")
            ax.set_title("GPU events" if clock == "event" else "Synchronized wall clock")
            ax.spines[["right", "top"]].set_visible(False)
        axes[0].legend(frameon=False, loc="upper right", fontsize=9)
        fig.suptitle("T8 block replication with frozen choices", fontweight="bold")
        fig.savefig(folder / "replication.png", dpi=160)
        plt.close(fig)
    later = records("late_scaling")
    if later:
        fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), layout="constrained", sharex=True)
        for source, name, color in zip(
            (records("scaling"), later),
            ("First step", "Step 64"),
            ("#965900", "#12698a"),
            strict=True,
        ):
            for ax, (ref, method) in zip(axes, (("Bm", "Cm"), ("A", "E")), strict=True):
                eligible = [
                    r
                    for r in source
                    if int(r["t"]) <= 16 and (method != "E" or int(r["t"]) in (2, 4, 8))
                ]
                ax.plot(
                    [int(r["t"]) for r in eligible],
                    [ratio(r, ref, method) for r in eligible],
                    color=color,
                    marker="o",
                    label=name,
                )
        for ax in axes:
            ax.grid(axis="y", alpha=0.2)
            ax.axhline(1, color="#64748b", linestyle="--")
            ax.axvline(8.5, color="#999999", linestyle=":")
            ax.set_ylabel("GPU speedup (×)")
            ax.spines[["right", "top"]].set_visible(False)
        axes[0].set_title("Native grouped vs direct Triton · matched tiles", loc="left")
        axes[0].legend(frameon=False)
        axes[1].set_title("Implicit owner vs automatic vLLM · eligible shapes", loc="left")
        axes[1].set_xticks([1, 2, 3, 4, 6, 7, 8, 9, 12, 16])
        axes[1].set_xlabel("Executed tokens · native Triton groups from T9")
        fig.savefig(folder / "decode_step.png", dpi=160)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE / "results/block")
    p.add_argument("--out", type=Path, default=BASE / "results/comparison")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    rows, grid = results(a.root, a.out)
    controls(a.root, a.out)
    plots(rows, grid, BASE / "plots")
    supplements(a.out, BASE / "plots")


if __name__ == "__main__":
    main()
