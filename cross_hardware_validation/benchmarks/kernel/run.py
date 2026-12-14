"""Phase 2A, single-GPU complete-block validation. Run from the project root."""

import argparse
import gc
import json
import math
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch

from cross_hardware_validation.profiling.focus import profile
from implicit_grouping.benchmarks.arms import catalog
from implicit_grouping.benchmarks.run import INPUTS, generated, read_inputs, realizer
from vllm_main_integration.environment.verify import VERSION

from .design import TAGS, choose, frozen_specs, jobs, read, search_space, valid, write
from .device import Bundle, manifest

COHORTS = ("templated", "varied")
PHASES = ("decode", "prefill")


def states(cohort, phase, t, g, layer):
    step = 1 + max(0, g - 2) % 4
    return [read_inputs(INPUTS[cohort], phase, t, g, layer, step, alt) for alt in (False, True)]


class Study:
    def __init__(self, a):
        self.a = a
        self.root = a.out
        self.start = time.monotonic()
        self.raw = a.out / "raw"
        self.smoke = a.smoke
        self.bundle = None

    def begin(self, label, e, t, layer=0):
        self.bundle = None
        gc.collect()
        torch.cuda.empty_cache()
        self.label, self.e, self.t, self.layer = label, e, t, layer
        snapshot = self.a.snapshot if label == "real" else None
        self.bundle = Bundle(snapshot, e, layer, self.root / f"factory_{label}_{e}_{layer}.json")
        self.basis = realizer(self.bundle.model.weights[2])
        if self.bundle.auto is not None:
            # Never initiate a backend tactic search on a confirmation group,
            # including on a new layer or after resuming a frozen search.
            if snapshot:
                for n in (2, 8) if layer == 0 else (2,):
                    self.bundle.tune_auto(states("templated", "decode", n, 0, layer)[0])
            else:
                self.bundle.tune_auto(generated(e, t, "uniform", 101, self.basis)[0][0])

    def run_case(self, specs, split, family, group, cohort=None, rounds=50):
        if cohort:
            values = states(cohort, family, self.t, group, self.layer)
            expected = None
        else:
            values, expected = generated(self.e, self.t, family, group, self.basis)
        seed = 2731 + 23 * group + self.layer * 31 + sum(map(ord, family + (cohort or "")))
        row = self.bundle.measure(values, specs, seed, 3 if self.smoke else rounds, expected)
        row.update(
            split=split,
            family=family,
            group=group,
            cohort=cohort,
            layer=self.layer,
            seed=seed,
            controlled=self.bundle.auto is not None,
        )
        if not valid(row, "shipped") and "shipped" in specs:
            raise ValueError("Invalid shipped Triton comparison")
        active = row["occupancy"][0]["active"]
        details = {}
        for arm, (tag, cfg) in specs.items():
            cfg = cfg or row["path"]["config"]
            mode = (
                row["path"]["path"] if tag == "A" else ("implicit" if tag == "owner" else "grouped")
            )
            useful = self.t * 8 if mode == "direct" else active
            columns = math.ceil(2048 / cfg["BLOCK_SIZE_N"])
            # Both projections emit 2048 columns. For the tested 8T <= E and BM >= T
            # the descriptor capacity is exactly one M tile per assignment.
            details[arm] = dict(
                path=mode,
                fallback=False,
                useful_m=useful,
                useful_per_projection=useful * columns,
                grid_per_projection=[8 * self.t * columns, 1, 1],
            )
        row["launch_from_dispatch"] = details
        return row

    def checkpoint(self, name, make):
        path = self.raw / (name + ".json.gz")
        if path.is_file():
            return read(path)
        rows = []
        for row in make():
            rows.append(row)
            if len(rows) % 10 == 0:
                print(name, len(rows), flush=True)
        write(path, rows)
        print(name, len(rows), round(time.monotonic() - self.start, 2), "seconds", flush=True)
        return rows

    def selection(self, label):
        dest = self.root / ("selection.json" if label == "real_t2" else f"selection_{label}.json")
        if dest.is_file():
            return read(dest)
        tiles = search_space(
            catalog(self.e, self.t), sm90=torch.cuda.get_device_capability() == (9, 0)
        )
        if self.smoke:
            tiles = tiles[:2]
        tags = "ABCDE" if self.e == 64 else "ABCD"
        fixed = {"shipped": ("A", None)}
        fixed.update(
            {
                k: (TAGS[k], tiles[0])
                for k in tags
                if k != "D" or tiles[0]["BLOCK_SIZE_M"] in (16, 32)
            }
        )

        def screen():
            if self.label == "real":
                yield self.run_case(fixed, "screen", "decode", 0, "templated", 12)
                if self.t == 2:
                    yield self.run_case(fixed, "screen", "prefill", 0, "varied", 12)
                    for n in (0, 1, 2, 4, 8):
                        yield self.run_case(fixed, "screen", f"overlap_{n}", 101, rounds=12)
            else:
                yield self.run_case(fixed, "screen", "uniform", 101, rounds=12)

        screened = self.checkpoint("screen_" + label, screen)
        grid = jobs(tiles, tags)

        def tune():
            if self.label == "real":
                for c in COHORTS:
                    for phase in PHASES if self.t == 2 else ["decode"]:
                        yield self.run_case(grid, "tune", phase, 1, c, 12)
                if self.t == 2:
                    yield self.run_case(grid, "tune", "overlap_0", 102, rounds=12)
            else:
                for family in ("uniform", "disjoint", "moderate"):
                    yield self.run_case(grid, "tune", family, 102, rounds=12)

        training = self.checkpoint("tune_" + label, tune)
        decision = choose(training, screened, tiles, self.a.serving_choices)
        decision.update(
            backend=self.bundle.info["automatic"]["backend"],
            controlled=self.bundle.auto is not None,
            smoke=self.smoke,
        )
        write(dest, decision)
        print("frozen", label, decision["selected"], decision["candidate"], flush=True)
        return decision

    def diagnostic(self, name, row, specs):
        dest = self.root / "profiles" / (name + ".json.gz")
        if dest.exists() or self.a.no_profile:
            return
        if row["cohort"]:
            x = states(row["cohort"], row["family"], self.t, row["group"], self.layer)[0]
        else:
            x = generated(self.e, self.t, row["family"], row["group"], self.basis)[0][0]
        try:
            outputs = profile(self.bundle, x, specs)
            outputs.update(
                ids=row["ids"][0],
                input=row["inputs"][0],
                path=row["path"],
                layer=self.layer,
                group=row["group"],
                cohort=row["cohort"],
            )
            write(dest, outputs)
        except Exception as exc:
            print("CUPTI unavailable", name, repr(exc), flush=True)
            write(dest, dict(unavailable=repr(exc)))
        if torch.cuda.get_device_capability() == (9, 0) and name != "real_t2_disjoint":
            from cross_hardware_validation.profiling.instructions import collect

            try:
                evidence = collect(self.bundle, x, specs)
            except Exception as exc:
                print("Instruction inspection unavailable", repr(exc), flush=True)
                evidence = dict(error=repr(exc))
            write(self.root / "instructions" / (name + ".json"), evidence)

    def real(self):
        self.begin("real", 64, 2)
        choice = self.selection("real_t2")
        specs = frozen_specs(choice)
        for layer in [0] if self.smoke else [0, 8, 15]:
            if layer:
                self.begin("real", 64, 2, layer)
            if self.bundle.info["automatic"]["backend"] != choice["backend"]:
                raise RuntimeError("Backend changed across pretrained layers")
            rows = self.checkpoint(
                f"real_t2_l{layer}",
                lambda: (
                    self.run_case(specs, "real", p, g, c)
                    for c in COHORTS
                    for p in PHASES
                    for g in ([2] if self.smoke else range(2, 7))
                ),
            )
            for row in rows:
                if row["family"] == "decode" and (
                    self.smoke
                    or (layer == 0 and row["group"] == 6 and row["cohort"] == "templated")
                    or (layer == 8 and row["group"] == 2 and row["cohort"] == "varied")
                ):
                    label = "shared" if row["occupancy"][0]["duplicates"] else "disjoint"
                    self.diagnostic("real_t2_" + label, row, specs)
            if not layer:
                self.t = 8
                t8 = frozen_specs(self.selection("real_t8"))
                subset = self.checkpoint(
                    "real_t8_l0",
                    lambda: (
                        self.run_case(t8, "real", "decode", g, c)
                        for c in COHORTS
                        for g in ([2] if self.smoke else range(2, 7))
                    ),
                )
                self.diagnostic("real_t8", subset[0], t8)
                self.t = 2
                self.checkpoint(
                    "overlap",
                    lambda: (
                        self.run_case(specs, "overlap", f"overlap_{n}", g)
                        for n in ([0, 4] if self.smoke else range(9))
                        for g in ([5] if self.smoke else range(5, 10))
                    ),
                )
        self.bundle = None

    def synthetic(self):
        for e in (64, 128, 256):
            if self.a.optional_seconds and time.monotonic() - self.start >= self.a.optional_seconds:
                print("Stopped before next synthetic bank at the time limit", flush=True)
                return
            self.begin("synthetic", e, e // 32)
            label = f"e{e}_t{self.t}"
            specs = frozen_specs(self.selection(label))
            sample = self.checkpoint(
                label,
                lambda: (
                    self.run_case(specs, "synthetic", kind, g, rounds=25)
                    for kind in ("uniform", "disjoint", "moderate", "identical")
                    for g in (
                        range(301, 301 + (1 if self.smoke else 25))
                        if kind == "uniform"
                        else ([201] if self.smoke else range(201, 204))
                    )
                ),
            )
            if e == 256:
                self.diagnostic("e256_t8_uniform", sample[0], specs)
        self.bundle = None


@torch.inference_mode()
def main(a):
    if version("vllm") != VERSION or os.environ.get("PHASEMOE_TILES_JSON"):
        raise RuntimeError("Expect the verified vLLM runtime and stock catalog")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    a.out.mkdir(parents=True, exist_ok=True)
    info = manifest()
    dest = a.out / "runtime.json"
    if dest.exists():
        old = read(dest)
        if (
            old["smoke"] != a.smoke
            or old["device"] != info["device"]
            or old["packages"] != info["packages"]
        ):
            raise RuntimeError("Cannot resume across different devices, packages or smoke modes")
    info["smoke"] = a.smoke
    stamp = time.time_ns()
    write(dest if not dest.exists() else a.out / f"resume_{stamp}.json", info)
    print("runtime", json.dumps(info), flush=True)
    # Router helpers import the legacy package setup before any model construction.
    from common import TelemetryLog

    study = Study(a)
    with TelemetryLog(a.out / f"telemetry_{stamp}.csv"):
        study.real()
        from .reduce import reduce

        reduce(a.out)
        if not a.real_only:
            study.synthetic()
            reduce(a.out)
    if os.environ.get("CUTE_DSL_DUMP_DIR"):
        from cross_hardware_validation.profiling.instructions import production_dumps

        dump = production_dumps(Path(os.environ["CUTE_DSL_DUMP_DIR"]))
        write(a.out / "instructions" / "cute.json", dump)
        print("CuTeDSL PTX artifacts", len(dump), flush=True)
    print("Phase 2A complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--serving-choices", default="BCDE")
    parser.add_argument("--optional-seconds", type=int, default=300)
    parser.add_argument("--real-only", action="store_true")
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
