"""Pair the applied static dispatch change with each pinned automatic control."""

import argparse
import gc
import hashlib
import json
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch

from .boundary import overlay


def pairs(root, real, e):
    label = "real" if real else f"e{e}_t{e // 32}"
    name = f"frozen_{label}.json"
    tiles = {"shipped": None}
    for path, label in [(root, "initial"), (root / "repeat", "repeat")]:
        tiles[label] = json.loads((path / name).read_text())["configs"]["A"]
    if real:
        prior = Path(__file__).resolve().parents[2] / "vllm_main_integration/results/raw"
        tiles["prior"] = json.loads((prior / "frozen.json").read_text())["2"]["configs"]["A"]
    return {f"{tag}_{name}": (tag, cfg) for name, cfg in tiles.items() for tag in ("A", "boundary")}


@torch.inference_mode()
def measure(a, root):
    from implicit_grouping.benchmarks import arms, checks
    from implicit_grouping.benchmarks.run import generated, model_for, real_states, realizer, record
    from router_generated_schedule.measure import runfile
    from vllm_main_integration.environment.verify import VERSION

    assert version("vllm") == VERSION
    expected = json.loads((a.out / "boundary_checks.json").read_text())["sources"]
    for mod in (arms.EXPERTS, arms.OPS):
        source = Path(mod.__file__).resolve()
        assert source.is_relative_to(root)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected[source.name]

    prepare = arms.NATIVE_PREP

    def stock(*args, **kwargs):
        # Restore the original predicate, including for the untouched reference.
        assert kwargs.pop("prefer_grouped") is True
        desc = prepare(*args, **kwargs)
        assert desc[0] is None
        return desc

    def applied(*args, **kwargs):
        assert kwargs["prefer_grouped"] is True
        desc = prepare(*args, **kwargs)
        assert desc[0] is not None
        return desc

    class Trial(arms.Experiment):
        @contextmanager
        def active(self, **kwargs):
            choice = applied if self.tag == "boundary" else stock
            with super().active(**kwargs) as fn:
                with patch.object(arms.EXPERTS, "_prepare_expert_assignment", choice):
                    yield fn

    raw = a.out / "boundary" / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    with (
        patch.object(arms, "NATIVE_PREP", stock),
        patch.object(checks, "Experiment", Trial),
        runfile(raw / "boundary.json.gz", "applied native grouping at equality") as data,
    ):
        data.update(vllm=VERSION, patched_sources=expected)
        for layer in (0, 8, 15):
            model = model_for(a, layer)
            specs = pairs(a.out, True, 64)
            for cohort in ("templated", "varied"):
                for kind in ("decode", "prefill"):
                    for g in range(2, 7):
                        states = real_states(cohort, kind, g, layer)
                        record(
                            data,
                            model,
                            states,
                            specs,
                            8701 + layer * 41 + g,
                            50,
                            cohort + "_" + kind,
                            g,
                            layer,
                        )
            del model
            gc.collect()
        for e in (64, 128, 256):
            model = arms.synthetic_model(e)
            basis = realizer(model.weights[2])
            specs = pairs(a.out, False, e)
            for g in range(401, 406):
                for i, family in enumerate(arms.routes.FAMILIES):
                    states, ids = generated(e, e // 32, family, g, basis)
                    record(
                        data, model, states, specs, 1891 + 43 * g + i, 50, family, g, expected=ids
                    )
            del model
            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="phasemoe-static-") as folder:
        overlay(Path(folder))
        measure(args, Path(folder))
