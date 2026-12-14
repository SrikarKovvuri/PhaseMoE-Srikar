"""Pinned, single-GPU factory runner. One resident expert bank at a time."""

import argparse
import gc
import hashlib
import json
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median

import torch

from router_generated_schedule.measure import runfile
from vllm_main_integration.benchmarks.overlap import realizer
from vllm_main_integration.benchmarks.run import model_for, read_inputs
from vllm_main_integration.environment.verify import VERSION

from .arms import catalog, routes, synthetic_model, target_x
from .checks import measure

HERE = Path(__file__).resolve().parents[1]
V = HERE.parent / "vllm_main_integration"
INPUTS = {
    "prior": HERE.parent / "retest_vllm/inputs/states.safetensors",
    "templated": V / "baseline/inputs/states.safetensors",
    "varied": V / "baseline/external/states.safetensors",
}
DEV = (101, 102)
HELD = range(201, 206)


def methods(e, t, *, screen=False, real=False):
    tags = ["A", "direct", "grouped"]
    if (e == 64 or not screen) and t <= 8:
        tags.append("builder")
    if not screen and t in (2, 4, 8):
        tags.append("owner")
    if real:
        tags.append("D_parallel")
    return tags


def matched(e, t, tags):
    cfg = catalog(e, t)[0]
    return {"shipped": ("A", None), **{k: (k, cfg) for k in tags + ["free"]}}


def record(data, model, states, specs, seed, rounds, kind, group, layer=0, expected=None):
    with model.context(len(states[0])):
        row = measure(model, states, specs, seed, rounds, expected)
    row.update(kind=kind, group=group, layer=layer, seed=seed)
    data["rows"].append(row)
    times = {
        k.split("/")[0]: round(median(v["event"]), 1)
        for k, v in row["timing"]["samples_us"].items()
    }
    print(
        kind,
        layer,
        group,
        row["experts"],
        row["tokens"],
        row["path"]["path"],
        row["occupancy"][0]["active"],
        times,
        flush=True,
    )
    return row


def real_states(cohort, kind, group, layer):
    step = 1 + max(0, group - 2) % 4
    return [read_inputs(INPUTS[cohort], kind, 2, group, layer, step, alt) for alt in (False, True)]


def generated(e, t, family, group, basis):
    # Alternate has independent labels and, at the endpoints, opposite occupancy.
    other = "identical" if family in ("disjoint", "overlap_0") else "uniform"
    if family in ("identical", "overlap_8") and t * 8 <= e:
        other = "disjoint"
    targets = [routes.routes(e, t, family, group), routes.routes(e, t, other, group + 5000)]
    return [target_x(ids, basis) for ids in targets], targets


def tune(a, data, model, e, t, real):
    tags = methods(e, t, real=real)
    configs = catalog(e, t)
    specs = {f"{tag}_{i}": (tag, cfg) for tag in tags for i, cfg in enumerate(configs)}
    scores = defaultdict(list)
    invalid = set()
    if real:
        inputs = [
            (kind, g, real_states("prior", kind, g, 0), None)
            for g, kind in enumerate(("decode", "prefill"))
        ]
    else:
        basis = realizer(model.weights[2])
        inputs = [
            (family, g, *generated(e, t, family, g, basis))
            for g in DEV
            for family in routes.families(e, t)
        ]
    for i, (kind, g, states, expected) in enumerate(inputs):
        if i == 0:
            record(
                data,
                model,
                states,
                matched(e, t, tags),
                337 + e,
                9,
                "matched_" + kind,
                g,
                expected=expected,
            )
        row = record(
            data, model, states, specs, 7311 + e + i, a.train_rounds, kind, g, expected=expected
        )
        samples = row["timing"]["samples_us"]
        for name in specs:
            if not all(c["passed"] for c in row["checks"][name]):
                invalid.add(name)
            scores[name].append(median(samples[name + "/graph"]["event"]))
    cost = {k: mean(v) for k, v in scores.items() if k not in invalid}
    selected = {}
    for tag in tags:
        valid = [n for n, (method, _) in specs.items() if method == tag and n in cost]
        if valid:
            selected[tag] = min(valid, key=cost.get)
    static = min(
        (k for k in selected if k in ("direct", "grouped", "owner")),
        key=lambda k: cost[selected[k]],
    )
    frozen = dict(
        configs={k: specs[v][1] for k, v in selected.items()},
        selected=selected,
        cost=cost,
        invalid=sorted(invalid),
        static=static,
        catalog=configs,
    )
    label = "real" if real else f"e{e}_t{t}"
    with (a.out / f"frozen_{label}.json").open("x") as f:
        json.dump(frozen, f, indent=2)
    print("Frozen", label, selected, static, flush=True)


def confirmation(a, e, t, real):
    label = "real" if real else f"e{e}_t{t}"
    frozen = json.loads((a.out / f"frozen_{label}.json").read_text())
    cfgs = frozen["configs"]
    specs = matched(e, t, list(cfgs))
    specs.update({"tuned_" + tag: (tag, cfg) for tag, cfg in cfgs.items()})
    if not real and "owner" in cfgs:
        specs["owner_tile_free"] = ("free", cfgs["owner"])
        specs["owner_tile_direct"] = ("direct", cfgs["owner"])
        specs["owner_tile_grouped"] = ("grouped", cfgs["owner"])
    if real:
        old = json.loads((V / "results/raw/frozen.json").read_text())["2"]["configs"]
        for tag, historical in [("A", "A"), ("builder", "B"), ("D_parallel", "D_parallel")]:
            specs["prior_" + tag] = (tag, old[historical])
    return specs


def real_cases(a, data):
    specs = confirmation(a, 64, 2, True)
    for layer in (0, 8, 15):
        model = model_for(a, layer)
        data["factory"] = model.describe()
        for cohort in INPUTS:
            kinds = ["decode", "prefill"]
            if layer == 0 and cohort == "prior":
                kinds += ["old_decode", "old_prefill"]
            for kind in kinds:
                for g in range(2, 7):
                    states = real_states(cohort, kind, g, layer)
                    label = kind if kind.startswith("old_") else cohort + "_" + kind
                    record(
                        data, model, states, specs, 8036 + 91 * layer + g, a.rounds, label, g, layer
                    )
        del model
        gc.collect()


def synthetic(a, data, model):
    e = a.e
    basis = realizer(model.weights[2])
    shapes = [e // 32]
    if a.phase == "screen":
        shapes = [1, 2, 4, 8, 16]
    elif a.phase == "neighbors":
        shapes = [t for t in (2, 4, 8) if t != e // 32]
    for t in shapes:
        primary = t == e // 32
        if a.phase == "screen":
            specs = matched(e, t, methods(e, t, screen=True))
            groups = DEV if primary else DEV[:1]
            families = routes.families(e, t) if primary else ("uniform", "identical")
        elif a.phase == "overlap":
            specs = matched(e, t, methods(e, t, real=True))
            groups = range(5, 10)
            families = [f"overlap_{i}" for i in range(9)]
        elif a.phase == "neighbors":
            # Transfer one common geometry from development, without retuning
            # on these shapes. These are secondary, matched-tile comparisons.
            cfg = catalog(e, t)[2]
            specs = {"shipped": ("A", None)}
            specs.update({tag: (tag, cfg) for tag in methods(e, t) + ["free"]})
            groups, families = HELD, routes.families(e, t)
        else:
            specs = confirmation(a, e, t, False)
            groups, families = HELD, routes.families(e, t)
        for g in groups:
            for j, family in enumerate(families):
                states, expected = generated(e, t, family, g, basis)
                record(
                    data,
                    model,
                    states,
                    specs,
                    9301 + g * 31 + j,
                    a.rounds,
                    family,
                    g,
                    expected=expected,
                )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=["train_real", "real", "overlap", "screen", "train", "confirm", "neighbors"],
    )
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--e", type=int, default=64, choices=[64, 128, 256])
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--train-rounds", type=int, default=9)
    a = parser.parse_args()
    if version("vllm") != VERSION:
        raise RuntimeError("Expected verified main wheel")
    real = a.phase in ("train_real", "real", "overlap")
    if real and a.e != 64:
        parser.error("The pretrained checkpoint has 64 experts")
    label = a.phase if real else f"{a.phase}_e{a.e}"
    with runfile(a.out / "raw" / (label + ".json.gz"), "implicit " + label) as data:
        data["vllm"] = VERSION
        data["sources"] = {
            p.relative_to(HERE).as_posix(): hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for p in HERE.rglob("*.py")
        }
        if a.phase == "real":
            real_cases(a, data)
            return
        model = model_for(a, 0) if real else synthetic_model(a.e)
        data["factory"] = model.describe()
        if a.phase.startswith("train"):
            tune(a, data, model, a.e, a.e // 32, real)
        else:
            synthetic(a, data, model)


if __name__ == "__main__":
    main()
