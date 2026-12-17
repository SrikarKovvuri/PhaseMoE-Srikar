"""Three-device, five-pair comparison at T8. Read the independently reduced CSV."""

import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COLORS = ["#14776a", "#2b589f", "#a14929"]
RUNS = [
    ("primary", "RTX 4060", "2,048 × 512"),
    ("dimensions", "RTX 4060", "3,072 × 1,024"),
    ("h100", "H100", "2,048 × 512"),
    ("h100", "H100", "3,072 × 1,024"),
    ("l40s", "L40S", "2,048 × 512"),
    ("l40s", "L40S", "3,072 × 1,024"),
]


def render():
    rows = list(csv.DictReader((HERE / "results/pairwise.csv").open()))
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.65))
    fig.subplots_adjust(left=0.205, bottom=0.218, right=0.953, top=0.747, wspace=0.32)
    fig.text(
        0.034,
        0.925,
        "Where implicit grouping wins at eight decode tokens",
        size=22,
        weight="bold",
        color="#152d43",
    )
    fig.text(
        0.035,
        0.862,
        "GPU speedup over each tuned alternative  ·  five paired route groups  ·  BF16, 256 experts, top 8",
        color="#425b72",
        size=12,
    )
    focus = []
    for i, (ax, ref, title, lo, hi) in enumerate(
        zip(
            axes,
            ["direct", "sg", "builder"],
            ["Direct Triton", "SGLang alignment", "PhaseMoE builder"],
            [-1, -5, -5],
            [20, 5, 5],
        )
    ):
        ax.set_title(
            "vs. " + title, loc="left", fontsize=13, pad=11, weight="bold", color=COLORS[i]
        )
        ax.set_ylim(-0.55, 5.55)
        ax.set_xlim(lo, hi)
        ax.axvline(0, c="#8595a1", lw=1)
        ax.set_xticks([0, 5, 10, 15, 20] if not i else [-4, -2, 0, 2, 4])
        ax.set_xticklabels([f"{t}%" for t in ax.get_xticks()])
        ax.grid(axis="x", color="#dfebf0", lw=0.7)
        ax.set_yticks([])
        ax.tick_params(axis="x", colors="#476177", length=0, pad=8)
        for s in ax.spines.values():
            s.set_visible(False)
        for y in (1.5, 3.5):
            ax.axhline(y, c="#dfebf0", lw=0.9)
        for j, (run, gpu, shape) in enumerate(RUNS):
            y = 5 - j
            h, w = ("2048", "512") if not j % 2 else ("3072", "1024")
            (r,) = [
                x
                for x in rows
                if x["run"] == run
                and x["H"] == h
                and x["I"] == w
                and x["T"] == "8"
                and x["case"] == "late"
                and x["mode"] == "tuned"
                and x["reference"] == ref
                and x["candidate"] == "implicit"
            ]
            focus.append(
                dict(**r, without_trial0=median(float(r[f"trial{n}"]) for n in range(1, 5)))
            )
            l, m, u = [100 * (float(r[k]) - 1) for k in ("low", "event", "high")]
            if not i:
                ax.text(
                    -0.03,
                    y,
                    shape,
                    ha="right",
                    va="center",
                    fontsize=10.5,
                    color="#40516b",
                    transform=ax.get_yaxis_transform(),
                )
                if not j % 2:
                    ax.text(
                        -0.69,
                        y - 0.5,
                        gpu,
                        va="center",
                        weight="bold",
                        color="#142b44",
                        fontsize=11,
                        transform=ax.get_yaxis_transform(),
                    )
            ax.plot([l, u], [y, y], lw=2.1, c=COLORS[i], alpha=0.66, solid_capstyle="round")
            ax.scatter(
                [m], [y], marker="s" if r["pass5"] == "5" else "o", s=55, zorder=5, color=COLORS[i]
            )
            ax.text(
                m,
                y + 0.212,
                f"{m:+.2f}%",
                ha="center",
                va="bottom",
                weight="bold",
                color=COLORS[i],
                fontsize=9.4,
            )
    fig.text(
        0.035,
        0.092,
        "Squares clear 1.05× on GPU and synchronized wall time in all five groups. Lines show the GPU range, markers the median.",
        fontsize=10,
        color="#26455d",
    )
    fig.text(
        0.035,
        0.047,
        "Hidden × expert width  ·  Qwen3.5-35B routing IDs at steps 64 and 128  ·  synthetic weights and activations  ·  panels use different scales",
        fontsize=9.5,
        color="#526880",
    )
    fig.savefig(HERE / "three_gpus.png", dpi=168)
    with (HERE / "results/headline.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(focus[0]))
        w.writeheader()
        w.writerows(focus)


if __name__ == "__main__":
    render()
