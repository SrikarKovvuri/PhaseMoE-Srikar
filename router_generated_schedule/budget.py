"""Freeze native model tiles from the same catalog, round count and scoring rule as train.py."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(primary_path, model_path, frozen_path, choices_path):
    with gzip.open(primary_path, "rt") as f:
        primary = json.load(f)
    with gzip.open(model_path, "rt") as f:
        model = json.load(f)
    primary_sha, model_sha = digest(primary_path), digest(model_path)
    assert primary["status"] == model["status"] == "complete"
    assert json.loads(frozen_path.read_text())["training_sha256"] == primary_sha
    assert json.loads(choices_path.read_text())["training_sha256"] == model_sha
    assert model["public_freeze_sha256"] == digest(frozen_path)
    assert primary["capture_sha256"] == model["capture_sha256"]
    rounds = primary["rounds"]
    assert rounds > 0 and model["rounds"] >= rounds
    choices = {}
    for t in (1, 2, 3, 4, 8):
        catalog = primary["catalog"][str(t)]
        tags = [f"model_{i}" for i in range(len(catalog))]
        scores = {tag: [] for tag in tags}
        valid = dict.fromkeys(tags, True)
        rows = [row for row in model["rows"] if row["t"] == t]
        assert sorted((r["group"], r["kind"]) for r in rows) == [(0, "prefill"), (1, "decode")]
        for row in rows:
            assert [row["configs"][tag] for tag in tags] == catalog
            peers = [r for r in primary["rows"] if r["t"] == t and r["group"] == row["group"]]
            assert peers and all(r["x_sha256"] == row["x_sha256"] for r in peers)
            levels = {}
            for tag in tags:
                times = row["timing"]["samples_us"][tag + "/graph"]["event"][:rounds]
                assert len(times) == rounds and min(times) > 0
                levels[tag] = median(times)
                valid[tag] &= all(s["passed"] for s in row["arms"][tag])
            fastest = min(levels.values())
            for tag in tags:
                scores[tag].append(levels[tag] / fastest)
        winner = min((tag for tag in tags if valid[tag]), key=lambda tag: mean(scores[tag]))
        choices[str(t)] = dict(
            tag=winner,
            config=catalog[tags.index(winner)],
            scores={k: mean(v) for k, v in scores.items()},
            eligible=valid,
        )
    return dict(
        primary_training_sha256=primary_sha,
        model_training_sha256=model_sha,
        model_choices_sha256=digest(choices_path),
        frozen_sha256=digest(frozen_path),
        rounds_per_configuration_per_group=rounds,
        groups=[0, 1],
        rule=("Minimum mean group-normalized median graph-event time "
              "over the first matched-budget rounds"),
        choices=choices,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary-train", type=Path, required=True)
    p.add_argument("--model-train", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--model-choices", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = freeze(a.primary_train, a.model_train, a.frozen, a.model_choices)
    with a.out.open("x", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
