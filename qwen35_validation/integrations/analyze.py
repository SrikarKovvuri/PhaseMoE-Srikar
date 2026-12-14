"""CPU-only Qwen routing audit, uniform replay estimates and publication figure."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from .capture import read, verify

RESULTS = Path(__file__).resolve().parents[1] / "results"
SAMPLES = (1, 16, 64, 128)
PRIMARY = (0, 9, 19, 29, 39)
SPLITS = {"dev": 2, "heldout": 5, "unseen": 4}
DRAW = np.array([[1 - comb(8 - h, t) / comb(8, t) for t in range(1, 9)] for h in range(9)])
SETS = [np.array(list(combinations(range(8), t))) for t in range(1, 9)]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def uniform(t):
    return 1 - 256 * (1 - (1 - 8 / 256) ** t) / (8 * t)


def digest(data):
    # Independent of gzip timestamps, newline conversion and JSON formatting.
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def validate_hist(row, t):
    hist = row["histogram"]
    require(
        all(type(h) is int and h >= 0 for h in hist) and sum(hist) == 256, "Invalid expert counts"
    )
    require(hist[-1] > 0 and len(hist) - 1 == row["maximum"] <= t, "Peak occupancy mismatch")
    require(sum(h * i for i, h in enumerate(hist)) == t * 8, "Assignment total mismatch")
    require(256 - hist[0] == row["active"] == t * 8 - row["shared"], "Inconsistent active count")


def subset_from_ids(ids):
    """Equal weight to every possible subset of eight rows, with no replacement."""
    means = []
    for choice in SETS:
        packed = ids[choice].reshape(len(choice), -1)
        unique = 1 + (np.diff(np.sort(packed), axis=1) != 0).sum(axis=1)
        means.append(unique.mean())
    return np.array(means)


def inspect_case(case, row, step):
    require(
        case["request_ids"] == step["request_ids"] and case["input_ids"] == step["input_ids"],
        "Case row order differs from synchronized decode",
    )
    require(re.fullmatch(r"[0-9a-f]{64}", case["sha256"]), "Invalid state hash")
    ids = np.asarray(case["ids"])
    require(
        ids.shape == (8, 8) and ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < 256,
        "Invalid Qwen route shape or ID",
    )
    require(np.all(np.diff(np.sort(ids), axis=1) > 0), "Duplicate route within a token")
    loads = np.bincount(ids.ravel(), minlength=256)
    validate_hist(case, 8)
    require(
        np.bincount(loads).tolist() == case["histogram"] == row["histogram"],
        "Snapshot histogram differs from the raw invocation",
    )
    labels = np.asarray(step["categories"])
    for name in set(labels):
        subset = ids[labels == name]
        hist = np.bincount(np.bincount(subset.ravel(), minlength=256))
        require(
            hist.tolist() == row["categories"][name]["histogram"], "Category histogram mismatch"
        )
    # Each assignment pays 1/h of the work of an expert used by h tokens.
    credit = (1 - 1 / loads[ids]).mean(axis=1)
    require(abs(credit.sum() * 8 - row["shared"]) < 1e-10, "Lost category credit")
    return subset_from_ids(ids), credit


class Cell:
    def __init__(self):
        self.n = self.active = self.repeats = self.expected = self.max_load = self.disjoint = 0
        self.by_group = defaultdict(lambda: [0, 0])

    def add(self, g, r):
        n = r["active"] + r["shared"]
        self.n += 1
        self.active += r["active"]
        self.repeats += r["shared"]
        self.expected += uniform(n // 8) * n
        self.max_load = max(self.max_load, r["maximum"])
        self.disjoint += int(r["shared"] == 0)
        self.by_group[g][0] += r["shared"]
        self.by_group[g][1] += n

    def summary(self):
        group_values = [v / n for v, n in self.by_group.values()]
        n = self.active + self.repeats
        return dict(
            groups=len(group_values),
            calls=self.n,
            assignments=n,
            mean_unique=self.active / self.n,
            max_load=self.max_load,
            repeat_fraction=self.repeats / n,
            uniform_fraction=self.expected / n,
            group_min=min(group_values),
            group_max=max(group_values),
            disjoint_calls=self.disjoint,
        )


class Audit:
    def __init__(self, folder, manifest):
        self.folder = folder
        self.hashes = {}
        self.manifest = read(manifest)
        self.hashes["manifest"] = digest(self.manifest)
        self.eos = None
        model_file = folder.parent / "environment" / "manifest.json"
        if model_file.exists():
            model = read(model_file)["model"]
            self.hashes["model_config"] = digest(model)
            self.eos = model["text_config"]["eos_token_id"]
        self.table = defaultdict(lambda: defaultdict(Cell))
        self.credit = defaultdict(list)
        self.groups = defaultdict(list)
        self.hist = defaultdict(list)
        self.tensors = set()
        self.cases = []
        self.backends = Counter()
        self.validations = 0
        self.eos_requests = Counter()

    def load(self, name):
        data = read(self.folder / name)
        self.hashes[name] = digest(data)
        return data

    def collect(self):
        receipts = sorted(self.folder.glob("*_g*.accepted.json"))
        require(receipts, "No accepted capture groups")
        for receipt in receipts:
            meta = self.load(receipt.name)
            split, g, tag = meta["split"], meta["group"], meta["tag"]
            require(
                tag == f"{split}_g{g}" and receipt.name == tag + ".accepted.json",
                "Mismatched receipt",
            )
            self.group(split, g, self.load(tag + ".json"), self.load(tag + ".raw.json.gz"), meta)
        for split in ("dev", "heldout", *({"unseen"} & self.groups.keys())):
            require(self.groups[split] == list(range(SPLITS[split])), f"Incomplete split {split}")
        index = [json.loads(s) for s in (self.folder / "cases.jsonl").read_text().splitlines()]
        require(
            self.cases == index and len(self.tensors) == len(index), "Incomplete or duplicate index"
        )
        self.hashes["cases.jsonl"] = digest(index)
        self.hist = {s: np.stack(x) for s, x in self.hist.items()}

    def group(self, split, g, summary, raw, receipt):
        group = self.manifest[split][8 * g : 8 * (g + 1)]
        mapping = {r["id"]: r for r in group}
        require([r["sha256"] for r in group] == receipt["signatures"], "Changed prompt manifest")
        outputs = receipt["token_ids"]
        stops = [tokens.index(self.eos) + 1 for tokens in outputs.values() if self.eos in tokens]
        self.eos_requests[split] += len(stops)
        require(all(len(o) == 129 for o in outputs.values()), "Expected 129 output tokens")
        verify(group, outputs, summary, raw)
        require(
            summary["invocations"] == len(raw["rows"]) == summary["observed_routes"]
            and summary["activated"] == 0
            and summary["arm"] == "A",
            "Non-stock or incomplete capture",
        )
        require(
            summary["paths"] == dict(Counter(r["path"] for r in raw["rows"])),
            "Path counts disagree",
        )
        self.backends.update(summary["paths"])
        self.groups[split].append(g)
        lookup = {(r["step"], r["layer"]): r for r in summary["cases"]}
        self.cases.extend(summary["cases"])
        hist = np.zeros((128, 40, 9), dtype=np.int32)
        for i, step in enumerate(raw["steps"]):
            phase, n = step["phase"], step["live"]
            d = step.get("decode_step")
            names = step["request_ids"]
            require(
                step["step"] == i
                and n > 0
                and step["executed"] >= n
                and step["starts"][0] == 0
                and step["starts"][-1] == n
                and len(step["starts"]) == len(names) + 1,
                "Invalid scheduler metadata",
            )
            require(
                phase in ("decode", "prefill") and (d is not None) == (phase == "decode"),
                "Unexpected phase",
            )
            require(
                [mapping[r]["category"] for r in names] == step["categories"],
                "Changed request categories",
            )
            widths = Counter()
            if d is not None:
                windows = ["all_128"]
                if d in SAMPLES:
                    windows.extend(["sampled_four", f"step_{d}"])
                    if d != 1:
                        windows.append("sampled_last_three")
                if d > 1:
                    windows.append("exclude_first")
                if len(set(step["input_ids"])) == 8:
                    windows.append("eight_distinct_input_ids")
                if d >= 113:
                    windows.append("last_16")
                if self.eos is not None and d < min(stops, default=130):
                    windows.append("before_first_config_eos")
            for k, req in enumerate(names):
                width = step["starts"][k + 1] - step["starts"][k]
                require(width > 0, "Empty request row")
                widths[step["categories"][k]] += width
                if d is not None:
                    require(
                        width == 1 and step["positions"][k] == mapping[req]["n"] + d - 1,
                        "Incorrect decode position",
                    )
            for layer in range(40):
                row = raw["rows"][i * 40 + layer]
                require(
                    (row["step"], row["layer"], row["phase"], row["live"], row["executed"])
                    == (i, layer, phase, n, step["executed"]),
                    "Incomplete layer coverage",
                )
                validate_hist(row, n)
                require(row["categories"].keys() == widths.keys(), "Missing category")
                for name, width in widths.items():
                    stats = row["categories"][name]
                    validate_hist(stats, width)
                    self.table["category"][split, phase, name, width].add(g, stats)
                self.table["phase"][split, phase].add(g, row)
                self.table["groups"][split, g, phase].add(g, row)
                self.table["size"][split, phase, n].add(g, row)
                if d is None:
                    continue
                period = "early" if d <= 16 else "middle" if d <= 64 else "late"
                for label in ("all", period):
                    self.table["layers"][split, layer, label].add(g, row)
                    self.table["period"][split, label].add(g, row)
                self.table["position"][split, d].add(g, row)
                for window in windows:
                    self.table["sensitivity"][split, "all_layers", window].add(g, row)
                    if layer in PRIMARY:
                        self.table["sensitivity"][split, "primary_five", window].add(g, row)
                hist[d - 1, layer, : len(row["histogram"])] = row["histogram"]
                if d in SAMPLES:
                    case = lookup[d, layer]
                    require((case["group"], case["split"]) == (g, split), "Wrong group")
                    self.tensors.add(case["file"])
                    means, credit = inspect_case(case, row, step)
                    np.testing.assert_allclose(means, hist[d - 1, layer] @ DRAW, atol=1e-10, rtol=0)
                    self.validations += 1
                    for cat, value in zip(step["categories"], credit, strict=True):
                        self.credit[split, cat, g].append(float(value))
        require(np.all(hist.sum(axis=2) == 256), "Missing decode histogram")
        self.hist[split].append(hist)

    def tables(self):
        headers = dict(
            phase=("phase",),
            groups=("group", "phase"),
            size=("phase", "live"),
            category=("phase", "category", "within_category_tokens"),
            position=("decode_step",),
            period=("period",),
            layers=("layer", "period"),
            sensitivity=("layers", "window"),
        )
        for name, stats in self.table.items():
            keys = ("split", *headers[name])
            yield (
                name,
                [
                    {**dict(zip(keys, k, strict=True)), **v.summary()}
                    for k, v in sorted(stats.items())
                ],
            )
        yield (
            "category_credit",
            [
                dict(split=s, category=cat, group=g, token_rows=len(v), repeat_credit=np.mean(v))
                for (s, cat, g), v in sorted(self.credit.items())
            ],
        )
        summary = []
        for split, category in sorted({(s, c) for s, c, _ in self.credit}):
            values = [v for (s, c, _), v in self.credit.items() if (s, c) == (split, category)]
            means = [np.mean(v) for v in values]
            summary.append(
                dict(
                    split=split,
                    category=category,
                    groups=len(means),
                    token_rows=sum(map(len, values)),
                    mean_credit=np.mean(np.concatenate(values)),
                    uniform_fraction=uniform(8),
                    group_min=min(means),
                    group_max=max(means),
                )
            )
        yield "category_summary", summary
        subsets = []
        for split, h in self.hist.items():
            means = h.mean(axis=(1, 2)) @ DRAW
            for t in range(1, 9):
                f = 1 - means[:, t - 1] / (8 * t)
                f[np.abs(f) < 1e-12] = 0
                subsets.append(
                    dict(
                        split=split,
                        t=t,
                        groups=len(f),
                        origin="synchronized T8" if t == 8 else "uniform subset estimate",
                        expected_unique=means[:, t - 1].mean(),
                        repeat_fraction=f.mean(),
                        uniform_fraction=uniform(t),
                        group_min=f.min(),
                        group_max=f.max(),
                        subsets_per_call=comb(8, t),
                    )
                )
        yield "subsets", subsets


def reuse(hist):
    # 256 minus the number of empty experts is the number of distinct IDs.
    return (hist[..., 0] - 192) / 64


def plot(audit, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    navy, teal, amber, muted, grid = "#13314a", "#087277", "#b55a20", "#49657a", "#d9e4e7"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": navy,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    h = audit.hist["heldout"]
    values = reuse(h) * 100
    matrix = values.mean(axis=0).T
    floor = uniform(8) * 100
    fig = plt.figure(figsize=(14.5, 10.5), facecolor="white")

    def label(x, y, text, size, **kw):
        return fig.text(x, y, text, fontsize=size, **kw)

    label(0.055, 0.954, "Qwen3.5-35B-A3B   /   Routed expert reuse", 21, weight="bold")
    label(
        0.055,
        0.922,
        "Five held-out groups of eight requests   ·   40 layers   ·   128 decode steps"
        "   ·   Native BF16 routing",
        11,
        color=muted,
    )
    label(0.935, 0.957, f"{values.mean():.2f}%", 22, ha="right", weight="bold", color=teal)
    label(0.935, 0.923, "Repeated assignments", 10, ha="right", color=teal)
    label(0.055, 0.866, "Reuse by layer and decode step", 12, weight="bold")
    label(0.751, 0.866, "Layer means", 12, weight="bold")
    heat = fig.add_axes([0.055, 0.363, 0.651, 0.472])
    cmap = LinearSegmentedColormap.from_list(
        "lagoon",
        [
            (0, "#f3f7f6"),
            (0.12, "#bbe0de"),
            (0.22, "#51ada8"),
            (0.32, "#18768b"),
            (0.55, "#16335d"),
            (1, "#431b42"),
        ],
    )
    cap = max(5, 5 * np.ceil(matrix.max() / 5))
    im = heat.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        extent=[0.5, 128.5, 39.5, -0.5],
        cmap=cmap,
        vmin=0,
        vmax=cap,
    )
    heat.set_yticks(range(40))
    heat.tick_params(axis="y", labelsize=7.6, pad=5)
    for i, tick in enumerate(heat.get_yticklabels()):
        if i in (0, 9, 19, 29, 39):
            tick.set_fontweight("bold")
            tick.set_color(navy)
    heat.set_ylabel("Language layer", labelpad=7)
    ticks = [1, 16, 32, 48, 64, 80, 96, 112, 128]
    heat.set_xticks(ticks)
    heat.tick_params(axis="x", pad=5)
    scale = fig.add_axes([0.492, 0.873, 0.214, 0.009])
    bar = fig.colorbar(
        im, cax=scale, orientation="horizontal", ticks=np.arange(0, cap + 1, 5 if cap <= 30 else 10)
    )
    bar.outline.set_visible(False)
    bar.ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    bar.ax.tick_params(labelsize=8)
    depth = fig.add_axes([0.751, 0.363, 0.184, 0.472])
    depth.set_ylim(39.5, -0.5)
    depth.set_yticks([0, 9, 19, 29, 39])
    depth.xaxis.set_major_formatter(PercentFormatter(100, 0))
    depth.grid(axis="x", color=grid, linewidth=0.8)
    by_layer = values.mean(axis=1)
    depth.fill_betweenx(np.arange(40), by_layer.min(0), by_layer.max(0), color=teal, alpha=0.15)
    depth.plot(by_layer.mean(0), np.arange(40), color=teal, lw=1.8, marker="o", ms=3)
    depth.axvline(floor, color=amber, ls="--", lw=1.5)
    depth.set_xlim(left=0)
    depth.locator_params(axis="x", nbins=5)
    label(0.055, 0.290, "Mean across all layers", 12, weight="bold")
    label(0.751, 0.290, "Smaller row subsets", 12, weight="bold")
    pos = fig.add_axes([0.055, 0.106, 0.651, 0.151])
    size = fig.add_axes([0.751, 0.106, 0.184, 0.151])
    for ax in (pos, size):
        ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.locator_params(axis="y", nbins=5)
    by_step = values.mean(axis=2)
    x = np.arange(1, 129)
    pos.fill_between(x, by_step.min(0), by_step.max(0), color=teal, alpha=0.15, label="Group range")
    pos.plot(x, by_step.mean(0), color=teal, lw=1.6, label="Held-out mean")
    pos.axhline(floor, color=amber, ls="--", lw=1.5, label="Uniform routing")
    pos.set_xlim(0.5, 128.5)
    pos.set_xticks(ticks)
    pos.set_ylim(bottom=0)
    pos.set_xlabel("Decode step", labelpad=4)
    pos.legend(loc="lower right", bbox_to_anchor=(1.01, 1.115), ncol=3, frameon=False, fontsize=9)
    size.set_xticks(range(1, 9))
    size.set_xlabel("Requests sampled", labelpad=4)
    t = np.arange(1, 9)
    subsets = 100 * (1 - (h.mean(axis=(1, 2)) @ DRAW) / (8 * t))
    size.fill_between(t, subsets.min(0), subsets.max(0), color=teal, alpha=0.15)
    size.plot(t, subsets.mean(0), color=teal, marker="o", ms=4, lw=1.7)
    size.plot(t, [100 * uniform(int(n)) for n in t], color=amber, lw=1.5, ls="--")
    size.set_ylim(bottom=0)
    label(
        0.055,
        0.026,
        "Reuse is the fraction of assignments beyond the first per routed expert. "
        "Smaller batches are exact expectations for uniform subsets of the same eight requests.",
        9,
        color=muted,
    )
    fig.savefig(path, dpi=155, metadata={"Software": "PhaseMoE"})
    plt.close(fig)


def run(folder, output, manifest=None):
    audit = Audit(folder, manifest or folder.parent / "workloads" / "manifest.json")
    audit.collect()
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in audit.tables():
        with (output / f"routing_{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    plot(audit, output / "routing_depth.png")
    held = reuse(audit.hist["heldout"])
    means = held.mean(axis=(0, 1))
    stats = dict(
        input_sha256=digest(audit.hashes),
        source_sha256=audit.hashes,
        frozen_groups=audit.groups,
        config_eos_token=audit.eos,
        prompts_producing_config_eos=audit.eos_requests,
        ordered_cases=len(audit.cases),
        verified_uniform_subset_cases=audit.validations,
        paths=audit.backends,
        checked_decode_layer_invocations=sum(len(x) * 128 * 40 for x in audit.hist.values()),
        uniform_t8=uniform(8),
        heldout_mean_unique=64 * (1 - held.mean()),
        heldout_repeat_fraction=held.mean(),
        heldout_group_fractions=held.mean((1, 2)).tolist(),
        heldout_no_reuse_fraction=(held == 0).mean(),
        heldout_first16=held[:, :16].mean(),
        heldout_last16=held[:, -16:].mean(),
        lowest_layer=int(means.argmin()),
        lowest_layer_mean=means.min(),
        highest_layer=int(means.argmax()),
        highest_layer_mean=means.max(),
    )
    (output / "routing_audit.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "source_sha256"}, indent=2))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=RESULTS / "capture")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS / "comparison")
    args = parser.parse_args()
    run(args.capture, args.out, args.manifest)
