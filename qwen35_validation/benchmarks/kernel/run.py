"""Reconstruct one pretrained MoE block at a time, tune on development, then confirm."""

import argparse
import csv
import gc
import hashlib
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .design import (
    CLOCKS,
    PRIMARY,
    SWEEP,
    catalog,
    center,
    collapsed,
    freeze,
    frozen_specs,
    grid_specs,
    layers,
    load_cases,
    matched_specs,
    read,
    save,
    tune,
)
from .patch import supports


def time_left():
    return float(os.getenv("PHASE_DEADLINE") or "inf") - time.time()


def check_time():
    if time_left() < 7:
        raise TimeoutError("PHASE_DEADLINE close; finished cases are saved")


def load(row):
    import torch

    if hashlib.sha256(row["file"].read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("Captured state checksum changed")
    return torch.load(row["file"], map_location="cpu", weights_only=True)


def stack(rows, t):
    """Join disjoint groups at a fixed step first. T64 also uses the next step."""
    import torch

    parts = []
    source = []
    for row in sorted(rows, key=lambda r: (r["step"], r["group"])):
        take = min(t, 8)
        source.append(
            dict(group=row["group"], step=row["step"], n=take, requests=row["request_ids"][:take])
        )
        parts.append(load(row)["x"][:take])
        t -= take
        if not t:
            return torch.cat(parts), source
    raise ValueError("Insufficient captured rows")


def specs_for(t, selection):
    specs = frozen_specs(selection)
    # Matched at the shipped tile for each actual shape. Keep independently
    # development-tuned T8 tiles frozen during the scaling study.
    for arm, spec in matched_specs(catalog(t)[0]).items():
        if arm != "A" and supports(arm, t):
            specs[arm + "m"] = spec
    specs["N"] = ("N", None)
    return specs


class Study:
    def __init__(self, args):
        from cross_hardware_validation.benchmarks.kernel.device import manifest

        self.args = args
        self.out = args.out
        self.rows = load_cases(args.states)
        self.dev = [r for r in self.rows if r["split"] == "dev"]
        self.confirm = [r for r in self.rows if r["split"] == args.split]
        self.bank = None
        if not self.confirm:
            raise ValueError(f"Missing {args.split} cases")
        self.path = args.out / args.split
        save(self.path / "system.json", manifest())
        self.selection = args.selection or args.out / "selection.json"

    def model(self, layer):
        from .engine import Bank

        if self.bank is None or self.bank.layer != layer:
            check_time()
            self.bank = None
            gc.collect()
            self.bank = Bank(self.args.model, layer, self.path)
        return self.bank

    def evaluate(
        self,
        name,
        layer,
        x,
        specs,
        *,
        t,
        group,
        step,
        phase,
        split="dev",
        full=False,
        expected=None,
        source=None,
        trace=False,
    ):
        file = self.path / phase / (name + ".json.gz")
        if file.exists():
            row = read(file)
            if (
                row["specs"] != {a: list(s) for a, s in specs.items()}
                or row["t"] != t
                or row["layer"] != layer
                or row["split"] != split
            ):
                raise ValueError(f"Checkpoint differs: {file}")
            return row
        check_time()
        bank = self.model(layer)
        if str(t) not in bank.info["warmups"]:
            if self.dev:
                warm, _ = stack([r for r in self.dev if r["layer"] == layer], t)
            else:
                # Fresh-allocation replay without a local development cache.
                import torch

                warm = torch.randn(
                    (t, 2048), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(73)
                )
            bank.warm(warm)
        seed = int.from_bytes(
            hashlib.sha256((split + "/" + phase + "/" + name).encode()).digest()[:4], "little"
        )
        row = bank.measure(
            x,
            specs,
            seed,
            15 if phase == "grid" else self.args.rounds,
            expected=expected,
            full=full,
            profile=self.path / "profiles" / name if trace else None,
        )
        row.update(group=group, step=step, phase=phase, split=split, source=source)
        save(file, row)
        failed = [a for a, c in row["checks"].items() if not c["passed"]]
        print(
            phase,
            name,
            "T",
            t,
            "U",
            row["active"],
            "failed",
            failed,
            "seconds left",
            round(time_left(), 1),
            flush=True,
        )
        return row

    def develop(self):
        from .safety import probe

        if self.selection.exists():
            return read(self.selection)
        if self.args.split != "heldout":
            raise ValueError("An independent repeat requires the previously frozen selection")
        tiles = catalog(8)
        grid, selected = [], []
        dev = [r for r in self.dev if (r["layer"], r["step"]) in ((0, 16), (19, 64))]
        if len(dev) != 4:
            raise ValueError("Expected four development inputs")
        dev.sort(key=lambda r: (r["layer"], r["group"]))
        for r in dev:
            layer, group, step = r["layer"], r["group"], r["step"]
            data = load(r)
            name = f"l{layer}_g{group}_s{step}"
            if not grid:
                # Shipped geometry first, before the independent per-arm sweep.
                matched = self.evaluate(
                    name,
                    layer,
                    data["x"],
                    matched_specs(tiles[0]),
                    t=8,
                    group=group,
                    step=step,
                    phase="matched",
                    expected=data,
                    full=True,
                    trace=True,
                )
                if not matched["passed"]:
                    raise RuntimeError("Shipped configuration failed a detailed development check")
            grid.append(
                self.evaluate(
                    name,
                    layer,
                    data["x"],
                    grid_specs(tiles),
                    t=8,
                    group=group,
                    step=step,
                    phase="grid",
                    expected=data,
                )
            )
        if not all(row["passed"] for row in grid):
            raise RuntimeError("Development grid failed numerical validation; inspect raw checks")
        tuning = tune(grid, tiles)
        save(self.path / "tuning.json", tuning)
        tests = probe(self.model(19), load(dev[-1])["x"], tuning["configs"])
        save(self.path / "safety.json", tests)
        if not all(r["passed"] for r in tests):
            raise RuntimeError("Padding or duplicate ownership check failed")
        for r in reversed(dev):
            layer, group, step = r["layer"], r["group"], r["step"]
            data = load(r)
            for t in (8, 4, 5, 6, 7):
                name = f"l{layer}_g{group}_s{step}_t{t}"
                selected.append(
                    self.evaluate(
                        name,
                        layer,
                        data["x"][:t],
                        frozen_specs(tuning),
                        t=t,
                        group=group,
                        step=step,
                        phase="development",
                        full=not selected,
                        expected=data if t == 8 else None,
                    )
                )
        if not all(row["passed"] for row in selected):
            raise RuntimeError("Candidate failed development checks")
        result = freeze(tuning, selected)
        result["layers"] = layers(self.dev)
        result["passed"] = True
        save(self.selection, result)
        print("Frozen", result["candidate"], result["eligible_sizes"], flush=True)
        return result

    def natural(self, selection):
        rows = []
        repeat = self.args.split == "unseen"
        for layer in PRIMARY if repeat else selection["layers"]["timed"]:
            cases = [r for r in self.confirm if r["layer"] == layer]
            if len(cases) != (16 if repeat else 20):
                raise ValueError("Incomplete natural group grid")
            for r in sorted(cases, key=lambda r: (r["group"], r["step"])):
                group, step = r["group"], r["step"]
                name = f"l{layer}_g{group}_s{step}_t8"
                data = load(r)
                first = group == 0 and step == 1
                rows.append(
                    self.evaluate(
                        name,
                        layer,
                        data["x"],
                        specs_for(8, selection),
                        t=8,
                        group=group,
                        step=step,
                        phase="natural",
                        split=self.args.split,
                        expected=data,
                        full=first,
                        source=r["request_ids"],
                        trace=first and layer == 0,
                    )
                )
            primary = [r for r in rows if r["layer"] in PRIMARY]
            save(
                self.path / "primary.json",
                dict(
                    layers=sorted({r["layer"] for r in primary}),
                    cases=len(primary),
                    passed=all(r["passed"] for r in primary),
                    **collapsed(primary),
                ),
            )
            save(
                self.path / f"layer_{layer}.json",
                collapsed([r for r in rows if r["layer"] == layer]),
            )
        return rows

    def scaling(self, selection, natural):
        rows = []
        # One input from each held-out group per layer for small T. Larger
        # diagnostic concatenations rotate the same pool; they are dependent.
        for layer in (0, 19, 39):
            cases = [r for r in self.confirm if r["layer"] == layer]
            for t in SWEEP:
                if t == 8:
                    rows.extend(r for r in natural if r["layer"] == layer and r["step"] == 1)
                    continue
                for g in range(5 if t <= 9 else 1):
                    rotated = [dict(r, group=(r["group"] - g) % 5) for r in cases]
                    x, source = stack(rotated, t)
                    for src in source:
                        src["group"] = (src["group"] + g) % 5
                    name = f"l{layer}_g{g}_s1_t{t}"
                    row = self.evaluate(
                        name,
                        layer,
                        x,
                        specs_for(t, selection),
                        t=t,
                        group=g,
                        step=1,
                        phase="scaling",
                        split=self.args.split,
                        source=source,
                    )
                    rows.append(row)
            save(self.path / "scaling.json", scaling_summary(rows))
        return rows


def scaling_summary(rows):
    result = {}
    by_size = defaultdict(list)
    for row in rows:
        by_size[row["t"]].append(row)
    for t, cases in sorted(by_size.items()):
        paths = cases[0]["dispatch"]
        result[t] = dict(
            cases=len(cases),
            mean_overlap=mean(r["overlap"] for r in cases),
            passed=all(r["passed"] for r in cases),
            paths={a: p["path"] for a, p in paths.items()},
            mean_us={
                clock: {arm: mean(center(r, arm, clock) for r in cases) for arm in paths}
                for clock in CLOCKS
            },
        )
    return result


def export(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "split",
                "phase",
                "layer",
                "step",
                "group",
                "t",
                "active",
                "overlap",
                "arm",
                "backend",
                "path",
                "activated",
                "useful_row_tiles",
                "event_us",
                "wall_us",
                "passed",
            ]
        )
        for row in rows:
            for arm, d in row["dispatch"].items():
                writer.writerow(
                    [
                        *[
                            row[k]
                            for k in (
                                "split",
                                "phase",
                                "layer",
                                "step",
                                "group",
                                "t",
                                "active",
                                "overlap",
                            )
                        ],
                        arm,
                        d["backend"],
                        d["path"],
                        d["active"],
                        (d["useful_tiles"] or {}).get("row_tiles"),
                        center(row, arm, "event"),
                        center(row, arm, "wall"),
                        row["checks"][arm]["passed"],
                    ]
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "out", "states"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--split", choices=("heldout", "unseen"), default="heldout")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--rounds", type=int, default=35)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        study = Study(args)
        selection = study.develop()
        natural = study.natural(selection)
        export(study.path / "natural.csv", natural)
        rows = list(natural)
        if args.split == "heldout":
            scaling = study.scaling(selection, natural)
            export(study.path / "scaling.csv", scaling)
            rows.extend(r for r in scaling if r["phase"] == "scaling")
        save(
            study.path / "status.json",
            dict(
                cases=len(rows),
                passed=all(r["passed"] for r in rows),
                failures=[
                    {k: r[k] for k in ("layer", "group", "step", "t")}
                    for r in rows
                    if not r["passed"]
                ],
            ),
        )
    if torch.distributed.is_initialized():
        from vllm.distributed import destroy_distributed_environment, destroy_model_parallel

        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
