"""Freeze strategies only after interleaving each strategy's development-winning configuration."""

import json
from statistics import mean, median

from .run import model_for, read_inputs
from .timing import Timed, paired
from .variants import Arm


def select(a, data):
    frozen = json.loads((a.out / "frozen.json").read_text())
    chosen = {}
    model = model_for(a, 0)
    for t in (2, 8):
        entry = frozen[str(t)]
        ranks = {k: [] for k in entry["configs"]}
        for group, kind in enumerate(("decode", "prefill")):
            x = read_inputs(a.inputs, kind, t, group, 0, 1)
            with model.context(t):
                arms = {k: Arm(model, x, k, cfg) for k, cfg in entry["configs"].items()}
                timed = {k: Timed(v.forward, v.active) for k, v in arms.items()}
                timing = paired(timed, 9209 + group * 100 + t, 50)
                for k in arms:
                    samples = timing["samples_us"]
                    ranks[k].append(
                        median(
                            x / y
                            for x, y in zip(
                                samples[k + "/graph"]["event"], samples["A/graph"]["event"]
                            )
                        )
                    )
                data["rows"].append(
                    dict(
                        kind=kind,
                        group=group,
                        layer=0,
                        live_t=t,
                        executed_t=t,
                        configs=entry["configs"],
                        timing=timing,
                    )
                )
        scores = {k: mean(r) for k, r in ranks.items()}
        native_arms = {"A", "B", "E", "F", "G", "G_native"}
        chosen[str(t)] = dict(
            winner=min(scores, key=scores.get),
            native_router_winner=min(native_arms & scores.keys(), key=scores.get),
            development_matched_ratio=scores,
        )
    with (a.out / "selected.json").open("x") as f:
        json.dump(chosen, f, indent=2)
    print(chosen, flush=True)
