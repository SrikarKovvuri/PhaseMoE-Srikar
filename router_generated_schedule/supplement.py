"""Reuse one resident layer for instrumentation, archived decode and remixed held-out requests."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from .data import HERE, load_weights
from .model_compare import run as compare_model
from .packed import build_packed_invoke
from .run import evaluate


@torch.inference_mode()
def run(args):
    w = load_weights(args.snapshot)
    reader = build_packed_invoke()
    base = dict(frozen=args.frozen, selection=args.selection, snapshot=args.snapshot, rounds=50)
    for mode, name, sizes, kinds, groups in (
        ("profile", "method_trace", [1, 2, 3, 4, 8], ["decode"], [2]),
        ("confirm", "prior_decode", [1], ["prior_decode"], list(range(2, 7))),
        ("confirm", "remix", [8], ["mixed_decode"], list(range(2, 7))),
    ):
        out = args.out / (name + ".json.gz")
        evaluate(
            SimpleNamespace(**base, mode=mode, sizes=sizes, kinds=kinds, groups=groups, output=out),
            w,
            reader,
        )
    compare_model(
        SimpleNamespace(
            **base,
            mode="confirm",
            sizes=[8],
            kinds=["mixed_decode"],
            output=args.out / "model_remix.json.gz",
            budget_choices=args.budget_choices,
            model_choices=args.model_choices,
        ),
        weights=w,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--frozen", type=Path, default=HERE / "frozen.json")
    p.add_argument("--selection", type=Path, default=HERE / "selection.json")
    p.add_argument("--budget-choices", type=Path, default=HERE / "budget_choices.json")
    p.add_argument("--model-choices", type=Path, default=HERE / "model_choices.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if any(
        (args.out / (n + ".json.gz")).exists()
        for n in ("method_trace", "prior_decode", "remix", "model_remix")
    ):
        p.error("Use a directory without previous supplemental runs")
    run(args)
