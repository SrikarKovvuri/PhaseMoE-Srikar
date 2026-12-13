"""Time the untouched model-selected modular backend head-to-head with complete candidates."""

import argparse
import hashlib
import json
from math import exp, log
from pathlib import Path
from statistics import mean, median

import torch

from .arms import Arm, methods
from .data import HERE, fingerprint, load_weights, load_x
from .measure import errors, graph, info, paired, reference, runfile, validate
from .modular import ModelBlock
from .packed import build_packed_invoke
from .train import catalog


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observe(fn, states, ref, x):
    x.copy_(states[0])
    g, out = graph(fn)
    checks = []
    for state, truth in zip(states, ref):
        x.copy_(state)
        eager = fn()
        g.replay()
        ef, gf = errors(eager, truth[3]), errors(out, truth[3])
        en, gn = errors(eager, truth[4]), errors(out, truth[4])
        eq = torch.equal(out, eager)
        checks.append(
            dict(
                ref_eager=ef,
                ref_graph=gf,
                native_eager=en,
                native_graph=gn,
                output_bitwise=torch.equal(eager, truth[4]),
                replay_bitwise=eq,
                passed=eq and all(a["passed"] for a in (ef, gf, en, gn)),
            )
        )
    x.copy_(states[0])
    return g, checks


@torch.inference_mode()
def run(a, weights=None):
    w = load_weights(a.snapshot) if weights is None else weights
    block = ModelBlock(*w, snapshot=a.snapshot)
    reader = build_packed_invoke()
    table = json.loads(a.frozen.read_text())["choices"]
    previous = json.loads(a.selection.read_text())["choices"]
    comparison = {} if a.mode == "train" else json.loads(a.model_choices.read_text())["choices"]
    equal_budget = None
    if a.budget_choices is not None:
        if a.mode != "confirm":
            raise ValueError("Equal-budget arm is a held-out control")
        equal_budget = json.loads(a.budget_choices.read_text())
        assert equal_budget["model_choices_sha256"] == digest(a.model_choices)
        assert equal_budget["frozen_sha256"] == digest(a.frozen)
    with runfile(a.output, "model-selected backend " + a.mode) as d:
        info(d, a)
        d.update(
            model=block.describe(),
            public_freeze_sha256=digest(a.frozen),
            selection_sha256=digest(a.selection),
        )
        if a.mode != "train":
            d["model_choices_sha256"] = digest(a.model_choices)
        if equal_budget is not None:
            d["budget_choices_sha256"] = digest(a.budget_choices)
            d["budget_training_tags"] = {t: v["tag"] for t, v in equal_budget["choices"].items()}
        for t in a.sizes:
            with block.context(t):
                configs = catalog(t)
                by_method = table[str(t)]
                scores, checks = {}, {}
                cases = (
                    [(0, "prefill"), (1, "decode")]
                    if a.mode == "train"
                    else [(group, kind) for group in range(2, 7) for kind in a.kinds]
                )
                for group, kind in cases:
                    states = [load_x(kind, t, group, alternate=b) for b in (False, True)]
                    x = states[0].clone()
                    truths = [reference(s, w) for s in states]
                    fns, results = {}, {}
                    arms = {
                        "functional_default": ("native", None),
                        "functional_tuned": ("native", by_method["native"]),
                    }
                    configs_now = {"model_default": None}
                    if a.mode == "train":
                        configs_now.update({f"model_{i}": cfg for i, cfg in enumerate(configs)})
                    else:
                        configs_now["model_tuned"] = comparison[str(t)]["modular_tuned_cfg"]
                        if equal_budget is not None:
                            configs_now["model_equal_budget"] = equal_budget["choices"][str(t)][
                                "config"
                            ]
                        arms.update(
                            {m: (m, by_method[m]) for m in methods(t) if m not in ("A", "native")}
                        )
                    for tag, cfg in configs_now.items():
                        fn = block.bind(x, cfg)
                        g, results[tag] = observe(fn, states, truths, x)
                        fns[tag + "/graph"] = g.replay
                        if a.mode != "train":
                            fns[tag + "/eager"] = fn
                    for tag, (m, cfg) in arms.items():
                        arm = Arm(x, *w, m, cfg, reader)
                        g, out = graph(arm.full)
                        results[tag] = []
                        for state, truth in zip(states, truths):
                            x.copy_(state)
                            results[tag].append(validate(arm, truth, g, out))
                        x.copy_(states[0])
                        fns[tag + "/graph"] = g.replay
                        if a.mode != "train":
                            fns[tag + "/eager"] = arm.full
                    timing = paired(fns, 4241 + 63 * t + group, n=a.rounds, warm=5)
                    d["rows"].append(
                        dict(
                            t=t,
                            group=group,
                            kind=kind,
                            arms=results,
                            configs=configs_now,
                            timing=timing,
                            x_sha256=fingerprint(x),
                        )
                    )
                    if a.mode == "train":
                        base = timing["samples_us"]["functional_default/graph"]["event"]
                        for tag, v in results.items():
                            checks[tag] = checks.get(tag, True) and all(r["passed"] for r in v)
                            times = timing["samples_us"][tag + "/graph"]["event"]
                            scores.setdefault(tag, []).append(
                                median(current / ref for current, ref in zip(times, base))
                            )
                    print(a.mode, "model", t, group, kind, flush=True)
                if a.mode == "train":
                    levels = {tag: exp(mean(map(log, v))) for tag, v in scores.items()}
                    model_tags = [
                        k for k in levels if k.startswith("model_") and k != "model_default"
                    ]
                    valid_models = [k for k in model_tags if checks[k]]
                    best_model = min(valid_models or model_tags, key=levels.get)
                    ranking = sorted(levels, key=levels.get)
                    eligible = [
                        k for k in ranking if checks[k] and (k not in model_tags or k == best_model)
                    ]
                    best = eligible[0] if eligible else None
                    comparison[str(t)] = dict(
                        modular_tuned_cfg=configs[int(best_model.split("_")[1])],
                        best_native=("model_tuned" if best == best_model else best),
                        best_model_training_tag=best_model,
                        ranking=ranking,
                        relative_times=levels,
                        correct=checks,
                        candidate=previous[str(t)]["candidate"],
                    )
        d["choices"] = comparison
    if a.mode == "train":
        with a.model_choices.open("x") as f:
            json.dump(dict(training_sha256=digest(a.output), choices=comparison), f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "confirm"])
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--frozen", type=Path, default=HERE / "frozen.json")
    p.add_argument("--selection", type=Path, default=HERE / "selection.json")
    p.add_argument("--model-choices", type=Path, default=HERE / "model_choices.json")
    p.add_argument("--budget-choices", type=Path)
    p.add_argument("--rounds", default=50, type=int)
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 3, 4, 8])
    p.add_argument(
        "--kinds",
        nargs="+",
        choices=["decode", "prefill", "mixed_decode"],
        default=["decode", "prefill"],
    )
    a = p.parse_args()
    if a.output.exists() or (a.mode == "train" and a.model_choices.exists()):
        p.error("Supply a fresh output path")
    run(a)
