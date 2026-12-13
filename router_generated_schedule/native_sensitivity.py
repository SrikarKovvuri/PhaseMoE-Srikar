"""Cross-check the training-selected candidate against every unchanged native arm."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

NATIVES = ("model_default", "model_tuned", "functional_default", "functional_tuned")


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return json.load(f)


def audit(raw, choices):
    natives = NATIVES
    if "budget_choices_sha256" in raw:
        natives += ("model_equal_budget",)
    cells = defaultdict(list)
    for row in raw["rows"]:
        cells[row["kind"], row["t"]].append(row)
        timing = row["timing"]
        methods = set(timing["samples_us"])
        assert all(
            len(order) == len(methods) and set(order) == methods for order in timing["orders"]
        )
        assert len(timing["orders"]) >= 50
    assert set(cells) == set(itertools.product(("decode", "prefill"), (1, 2, 3, 4, 8)))
    trial_rows, summaries = [], []
    for (kind, t), rows in sorted(cells.items()):
        assert sorted(row["group"] for row in rows) == list(range(2, 7))
        choice = choices["choices"][str(t)]
        candidate = choice["candidate"].split("/")[-1]
        eligible = {
            tag: all(s["passed"] for row in raw["rows"] if row["t"] == t for s in row["arms"][tag])
            for tag in (*natives, candidate)
        }
        for native in natives:
            train_tag = choice["best_model_training_tag"] if native == "model_tuned" else native
            if native == "model_equal_budget":
                train_tag = raw["budget_training_tags"][str(t)]
            eligible[native] &= choice["correct"][train_tag]
        assert eligible[choice["best_native"]]
        for mode, clock in itertools.product(("eager", "graph"), ("event", "wall")):
            group_rows = defaultdict(list)
            for row in rows:
                samples = row["timing"]["samples_us"]
                candidate_us = samples[candidate + "/" + mode][clock]
                for native in natives:
                    native_us = samples[native + "/" + mode][clock]
                    assert len(native_us) == len(candidate_us) == len(row["timing"]["orders"])
                    assert min(native_us) > 0 and min(candidate_us) > 0
                    ratios = [a / b for a, b in zip(native_us, candidate_us)]
                    differences = [a - b for a, b in zip(native_us, candidate_us)]
                    group_rows[native].append(
                        dict(
                            kind=kind,
                            t=t,
                            candidate=candidate,
                            mode=mode,
                            clock=clock,
                            comparator=native,
                            group=row["group"],
                            measured_native=native,
                            ratio=median(ratios),
                            saved_us=median(differences),
                            native_us=median(native_us),
                            candidate_us=median(candidate_us),
                        )
                    )
                # No per-round switching. Pick one entire measured native arm per held-out group.
                strongest = min(
                    (group_rows[n][-1] for n in natives if eligible[n]), key=lambda r: r["ratio"]
                )
                group_rows["per_group_strongest"].append(
                    dict(strongest, comparator="per_group_strongest")
                )
            for label, trials in group_rows.items():
                trial_rows.extend(trials)
                ratios = [r["ratio"] for r in trials]
                low, high = np.percentile(
                    [median(draw) for draw in itertools.product(ratios, repeat=5)], (2.5, 97.5)
                )
                correct = eligible[candidate] and eligible.get(label, True)
                summaries.append(
                    dict(
                        kind=kind,
                        t=t,
                        candidate=candidate,
                        mode=mode,
                        clock=clock,
                        comparator=label,
                        frozen=label == choice["best_native"],
                        correct=correct,
                        median_ratio=median(ratios),
                        min_ratio=min(ratios),
                        max_ratio=max(ratios),
                        bootstrap95_lo=low,
                        bootstrap95_hi=high,
                        median_saved_us=median(r["saved_us"] for r in trials),
                        all_five=correct and min(ratios) >= 1.05,
                    )
                )
    return trial_rows, summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--choices", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw, choices = load(args.raw), load(args.choices)
    assert raw["status"] == "complete"
    assert raw["model_choices_sha256"] == hashlib.sha256(args.choices.read_bytes()).hexdigest()
    trial_rows, summaries = audit(raw, choices)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in (
        ("native_sensitivity_trials", trial_rows),
        ("native_sensitivity", summaries),
    ):
        with (args.out / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=table[0].keys())
            w.writeheader()
            w.writerows(table)
